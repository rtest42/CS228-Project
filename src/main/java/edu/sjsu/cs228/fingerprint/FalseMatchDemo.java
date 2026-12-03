package edu.sjsu.cs228.fingerprint;

import com.machinezoo.sourceafis.FingerprintImage;
import com.machinezoo.sourceafis.FingerprintImageOptions;
import com.machinezoo.sourceafis.FingerprintMatcher;
import com.machinezoo.sourceafis.FingerprintTemplate;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.IntStream;
import java.util.stream.Stream;

/**
 * Demo only: prints impostor pairs that score below the threshold on the baseline
 * images but at or above it on a degraded set. Reads BMP files straight from disk
 * (no database), so results always match the files the demo server sees.
 * Nothing is written anywhere. Run from the project root so data/ resolves.
 *
 * Usage: FalseMatchDemo [baselineFolder] [degradedFolder] [threshold] [maxToPrint] [dataDir]
 */
public class FalseMatchDemo {

    private static final double DPI = 512.0; // same as importer and DemoServer
    private static final int MAX_SUBJECT_EXCLUSIVE = 100; // same subset as the evaluator
    private static final Pattern FILE = Pattern.compile("(\\d{3})_([LR]\\d)_(\\d+)\\.bmp", Pattern.CASE_INSENSITIVE);

    record Key(String subject, String finger, String impression) {
        String fingerId() {
            return subject + "|" + finger;
        }

        @Override
        public String toString() {
            return subject + "/" + finger + "/" + impression;
        }
    }

    record FalseMatch(Key a, Key b, double baselineScore, double degradedScore) {
    }

    static Map<Key, FingerprintTemplate> load(Path dir) throws IOException {
        if (!Files.isDirectory(dir)) throw new IllegalArgumentException("Folder not found: " + dir.toAbsolutePath());

        List<Path> files;
        try (Stream<Path> walk = Files.walk(dir)) {
            files = walk.filter(Files::isRegularFile)
                    .filter(p -> {
                        Matcher m = FILE.matcher(p.getFileName().toString());
                        return m.matches() && Integer.parseInt(m.group(1)) < MAX_SUBJECT_EXCLUSIVE;
                    })
                    .toList();
        }

        Map<Key, FingerprintTemplate> out = new ConcurrentHashMap<>();
        files.parallelStream().forEach(p -> {
            Matcher m = FILE.matcher(p.getFileName().toString());
            m.matches();
            try {
                FingerprintImage img = new FingerprintImage(Files.readAllBytes(p),
                        new FingerprintImageOptions().dpi(DPI));
                out.put(new Key(m.group(1), m.group(2).toUpperCase(), String.valueOf(Integer.parseInt(m.group(3)))),
                        new FingerprintTemplate(img));
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        });

        if (out.isEmpty()) throw new IllegalStateException("No images found in " + dir.toAbsolutePath());
        System.out.printf("[%s] Loaded %d templates from disk.%n", dir.getFileName(), out.size());
        return out;
    }

    static List<FalseMatch> findNewFalseMatches(Map<Key, FingerprintTemplate> base,
                                                Map<Key, FingerprintTemplate> deg,
                                                double threshold) {
        List<Key> keys = base.keySet().stream()
                .filter(deg::containsKey)
                .sorted(Comparator.comparing(Key::subject)
                        .thenComparing(Key::finger)
                        .thenComparing(Key::impression))
                .toList();
        int n = keys.size();
        Queue<FalseMatch> found = new ConcurrentLinkedQueue<>();

        IntStream.range(0, n - 1).parallel().forEach(i -> {
            Key a = keys.get(i);
            FingerprintMatcher degMatcher = new FingerprintMatcher(deg.get(a));
            FingerprintMatcher baseMatcher = null; // lazy: rarely needed
            for (int j = i + 1; j < n; j++) {
                Key b = keys.get(j);
                if (a.fingerId().equals(b.fingerId())) continue; // genuine pair

                double d = degMatcher.match(deg.get(b));
                if (d < threshold) continue; // not a false match under degradation

                if (baseMatcher == null) baseMatcher = new FingerprintMatcher(base.get(a));
                double s = baseMatcher.match(base.get(b));
                if (s < threshold) found.add(new FalseMatch(a, b, s, d)); // newly introduced
            }
        });

        return found.stream()
                .sorted(Comparator.comparingDouble((FalseMatch f) -> f.degradedScore() - f.baselineScore()).reversed())
                .toList();
    }

    public static void main(String[] args) throws Exception {
        String baseline = args.length > 0 ? args[0] : "CASIA-FingerprintV5(BMP)";
        String degraded = args.length > 1 ? args[1] : "CASIA-blur2";
        double threshold = args.length > 2 ? Double.parseDouble(args[2]) : 40;
        int maxToPrint = args.length > 3 ? Integer.parseInt(args[3]) : 20;
        Path dataDir = Path.of(args.length > 4 ? args[4] : "data");

        var base = load(dataDir.resolve(baseline));
        var deg = load(dataDir.resolve(degraded));

        System.out.printf("%nSearching for impostor pairs: baseline < %.0f, degraded >= %.0f ...%n", threshold, threshold);
        List<FalseMatch> hits = findNewFalseMatches(base, deg, threshold);

        System.out.printf("%nFound %,d newly false-matched impostor pairs.%n", hits.size());
        if (hits.isEmpty()) return;

        System.out.printf("%nTop %d by score increase (subject/finger/impression):%n", Math.min(maxToPrint, hits.size()));
        System.out.printf("%-18s %-18s %10s %10s%n", "Image A", "Image B", "Baseline", "Degraded");
        hits.stream().limit(maxToPrint).forEach(h ->
                System.out.printf("%-18s %-18s %10.2f %10.2f%n", h.a(), h.b(), h.baselineScore(), h.degradedScore()));
    }
}
