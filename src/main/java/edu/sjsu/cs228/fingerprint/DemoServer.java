package edu.sjsu.cs228.fingerprint;

import com.machinezoo.sourceafis.FingerprintImage;
import com.machinezoo.sourceafis.FingerprintImageOptions;
import com.machinezoo.sourceafis.FingerprintMatcher;
import com.machinezoo.sourceafis.FingerprintTemplate;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import com.sun.net.httpserver.HttpServer;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.URI;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executors;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Local demo server: pick two CASIA images by subject / hand / finger / impression,
 * and score them with SourceAFIS at every degradation level found under data/.
 *
 * Binds to 127.0.0.1 only. Run from the project root so that data/ resolves:
 *   java -cp "target\classes;target\dependency\*" edu.sjsu.cs228.fingerprint.DemoServer
 * Options: --port 8080  --data data  --page demo/index.html
 */
public class DemoServer {

    private static final double DPI = 512.0; // same value used by the importer
    private static final String CLEAN_DIR = "CASIA-FingerprintV5(BMP)";
    private static final Pattern DEGRADED =
            Pattern.compile("CASIA-(crop|rwin|blur|noise)([0-9]+(?:\\.[0-9]+)?)");
    private static final List<String> FAMILY_ORDER = List.of("clean", "crop", "rwin", "blur", "noise");
    private static final int MAX_CACHE = 4000;

    private record Level(String dir, String family, double value) {}

    private record Sample(int subject, char hand, int finger, int impression) {
        Path path(Path dataDir, String levelDir) {
            String name = String.format("%03d_%c%d_%d.bmp", subject, hand, finger, impression);
            return dataDir.resolve(levelDir)
                    .resolve(String.format("%03d", subject))
                    .resolve(String.valueOf(hand))
                    .resolve(name);
        }
    }

    private static class BadRequest extends RuntimeException {
        BadRequest(String message) { super(message); }
    }

    @FunctionalInterface
    private interface Handler {
        void handle(HttpExchange exchange) throws Exception;
    }

    private final Path dataDir;
    private final List<Level> levels;
    private final Map<String, FingerprintTemplate> templates = new ConcurrentHashMap<>();

    public DemoServer(Path dataDir) throws IOException {
        this.dataDir = dataDir;
        this.levels = scanLevels(dataDir);
    }

    // ---------------------------------------------------------------- levels

    private static List<Level> scanLevels(Path dataDir) throws IOException {
        List<Level> found = new ArrayList<>();

        if (Files.isDirectory(dataDir.resolve(CLEAN_DIR))) {
            found.add(new Level(CLEAN_DIR, "clean", 0));
        }
        if (Files.isDirectory(dataDir)) {
            try (Stream<Path> dirs = Files.list(dataDir)) {
                dirs.filter(Files::isDirectory).forEach(d -> {
                    String name = d.getFileName().toString();
                    Matcher m = DEGRADED.matcher(name);
                    if (m.matches()) {
                        found.add(new Level(name, m.group(1), Double.parseDouble(m.group(2))));
                    }
                });
            }
        }

        // Mildest first: window levels by decreasing area, blur/noise by increasing sigma.
        found.sort(Comparator.comparingInt((Level l) -> FAMILY_ORDER.indexOf(l.family()))
                .thenComparing((Level a, Level b) -> {
                    boolean area = a.family().equals("crop") || a.family().equals("rwin");
                    return area ? Double.compare(b.value(), a.value())
                            : Double.compare(a.value(), b.value());
                }));
        return found;
    }

    private Level level(String dir) {
        return levels.stream()
                .filter(l -> l.dir().equals(dir))
                .findFirst()
                .orElseThrow(() -> new BadRequest("Unknown level: " + dir));
    }

    // ------------------------------------------------------------ parameters

    private static String key(String prefix, String name) {
        return prefix.isEmpty() ? name
                : prefix + Character.toUpperCase(name.charAt(0)) + name.substring(1);
    }

    private static Sample sample(Map<String, String> query, String prefix) {
        try {
            int subject = Integer.parseInt(query.get(key(prefix, "subject")));
            String hand = query.get(key(prefix, "hand"));
            int finger = Integer.parseInt(query.get(key(prefix, "finger")));
            int impression = Integer.parseInt(query.get(key(prefix, "impression")));

            boolean valid = subject >= 0 && subject <= 499
                    && ("L".equals(hand) || "R".equals(hand))
                    && finger >= 0 && finger <= 3
                    && impression >= 0 && impression <= 4;
            if (!valid) throw new BadRequest("Value out of range");

            return new Sample(subject, hand.charAt(0), finger, impression);
        } catch (NumberFormatException | NullPointerException e) {
            throw new BadRequest("Missing or malformed parameter: " + e);
        }
    }

    private static Map<String, String> query(URI uri) {
        Map<String, String> map = new HashMap<>();
        String raw = uri.getRawQuery();
        if (raw == null) return map;

        for (String pair : raw.split("&")) {
            int eq = pair.indexOf('=');
            if (eq < 0) continue;
            map.put(URLDecoder.decode(pair.substring(0, eq), StandardCharsets.UTF_8),
                    URLDecoder.decode(pair.substring(eq + 1), StandardCharsets.UTF_8));
        }
        return map;
    }

    // -------------------------------------------------------------- matching

    private FingerprintTemplate template(Path path) {
        if (templates.size() > MAX_CACHE) templates.clear();

        return templates.computeIfAbsent(path.toString(), k -> {
            try {
                byte[] bytes = Files.readAllBytes(path);
                return new FingerprintTemplate(
                        new FingerprintImage(bytes, new FingerprintImageOptions().dpi(DPI)));
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        });
    }

    private String evaluate(Sample a, Sample b) {
        boolean sameFinger = a.subject() == b.subject() && a.hand() == b.hand()
                && a.finger() == b.finger();
        String truth = !sameFinger ? "impostor"
                : (a.impression() == b.impression() ? "identical" : "genuine");

        // Both images are degraded at the same level, as in the experiments.
        List<String> items = levels.parallelStream().map(l -> {
            Path pa = a.path(dataDir, l.dir());
            Path pb = b.path(dataDir, l.dir());
            if (!Files.isRegularFile(pa) || !Files.isRegularFile(pb)) {
                return "{\"dir\":" + quote(l.dir()) + ",\"missing\":true}";
            }
            double score = new FingerprintMatcher(template(pa)).match(template(pb));
            return String.format(Locale.ROOT, "{\"dir\":%s,\"score\":%.2f}", quote(l.dir()), score);
        }).toList();

        return "{\"truth\":" + quote(truth) + ",\"results\":[" + String.join(",", items) + "]}";
    }

    // -------------------------------------------------------------- handlers

    private void servePage(HttpExchange ex) throws IOException {
        String path = ex.getRequestURI().getPath();

        if (!path.equals("/") && !path.equals("/index.html")) {
            send(ex, 404, "text/plain; charset=utf-8",
                    "Not found".getBytes(StandardCharsets.UTF_8));
            return;
        }

        try (var input = getClass().getClassLoader()
                .getResourceAsStream("public/index.html")) {

            if (input == null) {
                send(ex, 404, "text/plain; charset=utf-8",
                        "Page not found: public/index.html"
                                .getBytes(StandardCharsets.UTF_8));
                return;
            }

            send(ex, 200, "text/html; charset=utf-8", input.readAllBytes());
        }
    }

    private void serveLevels(HttpExchange ex) throws IOException {
        List<String> items = new ArrayList<>();
        for (Level l : levels) {
            items.add(String.format(Locale.ROOT, "{\"dir\":%s,\"family\":%s,\"value\":%s}",
                    quote(l.dir()), quote(l.family()), Double.toString(l.value())));
        }
        sendJson(ex, 200, "[" + String.join(",", items) + "]");
    }

    private void serveImage(HttpExchange ex) throws IOException {
        Map<String, String> q = query(ex.getRequestURI());
        Level l = level(q.getOrDefault("level", ""));
        Path path = sample(q, "").path(dataDir, l.dir());

        if (!Files.isRegularFile(path)) {
            send(ex, 404, "text/plain; charset=utf-8", new byte[0]);
            return;
        }

        BufferedImage image = ImageIO.read(new ByteArrayInputStream(Files.readAllBytes(path)));
        if (image == null) throw new IOException("Cannot decode " + path);

        ByteArrayOutputStream png = new ByteArrayOutputStream();
        ImageIO.write(image, "png", png);
        ex.getResponseHeaders().set("Cache-Control", "max-age=3600");
        send(ex, 200, "image/png", png.toByteArray());
    }

    private void serveEvaluate(HttpExchange ex) throws IOException {
        Map<String, String> q = query(ex.getRequestURI());
        sendJson(ex, 200, evaluate(sample(q, ""), sample(q, "b")));
    }

    // --------------------------------------------------------------- plumbing

    private static HttpHandler guarded(Handler handler) {
        return ex -> {
            try {
                if (!"GET".equals(ex.getRequestMethod())) {
                    send(ex, 405, "text/plain; charset=utf-8", new byte[0]);
                } else {
                    handler.handle(ex);
                }
            } catch (BadRequest e) {
                sendJson(ex, 400, "{\"error\":" + quote(e.getMessage()) + "}");
            } catch (Exception e) {
                e.printStackTrace();
                sendJson(ex, 500, "{\"error\":" + quote(String.valueOf(e.getMessage())) + "}");
            } finally {
                ex.close();
            }
        };
    }

    private static void send(HttpExchange ex, int status, String type, byte[] body) throws IOException {
        ex.getResponseHeaders().set("Content-Type", type);
        ex.sendResponseHeaders(status, body.length == 0 ? -1 : body.length);
        if (body.length > 0) {
            try (OutputStream os = ex.getResponseBody()) {
                os.write(body);
            }
        }
    }

    private static void sendJson(HttpExchange ex, int status, String json) throws IOException {
        send(ex, status, "application/json; charset=utf-8", json.getBytes(StandardCharsets.UTF_8));
    }

    private static String quote(String s) {
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }

    public void start(int port) throws IOException {
        HttpServer server = HttpServer.create(
                new InetSocketAddress(InetAddress.getLoopbackAddress(), port), 0);
        server.createContext("/", guarded(this::servePage));
        server.createContext("/api/levels", guarded(this::serveLevels));
        server.createContext("/api/image", guarded(this::serveImage));
        server.createContext("/api/evaluate", guarded(this::serveEvaluate));
        server.setExecutor(Executors.newFixedThreadPool(8));
        server.start();

        System.out.printf("Demo running at http://localhost:%d  (%d levels found under %s)%n",
                port, levels.size(), dataDir.toAbsolutePath());
        if (levels.isEmpty()) {
            System.out.println("Warning: no CASIA-* folders found. Run the server from the project root.");
        }
    }

    static void main(String[] args) throws Exception {
        int port = 8080;
        Path data = Path.of("data");

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--port" -> port = Integer.parseInt(args[++i]);
                case "--data" -> data = Path.of(args[++i]);
                default -> throw new IllegalArgumentException(
                        "Unknown option: " + args[i]);
            }
        }

        new DemoServer(data).start(port);
    }
}