package edu.sjsu.cs228.fingerprint;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.fasterxml.jackson.dataformat.cbor.CBORFactory;
import com.machinezoo.sourceafis.*;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import com.sun.net.httpserver.HttpServer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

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
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executors;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Local demo server: pick two CASIA images by subject / hand / finger / impression and score them with SourceAFIS at every degradation level found under data/.
 * <p>
 * Binds to 127.0.0.1 only. Run from the project root so that data/ resolves:
 * java -cp "target\classes;target\dependency\*" edu.sjsu.cs228.fingerprint.DemoServer
 * Options: --port 8080  --data "data"
 */
public class DemoServer {

    private static final double DPI = 512.0; // same value used by the importer
    private static final String CLEAN_DIR = "CASIA-FingerprintV5(BMP)";
    private static final Pattern DEGRADED =
            Pattern.compile("CASIA-(crop|rwin|blur|noise)([0-9]+(?:\\.[0-9]+)?)");
    private static final List<String> FAMILY_ORDER = List.of("clean", "crop", "rwin", "blur", "noise");
    private static final int MAX_CACHE = 4000;
    private static final Logger logger = LoggerFactory.getLogger(DemoServer.class);

    private static final ObjectMapper JSON = new ObjectMapper();
    private static final ObjectMapper CBOR = new ObjectMapper(new CBORFactory());
    private static final double SOURCEAFIS_DPI = 500.0;
    private static volatile boolean dumped = false;

    private record Level(String dir, String family, double value) {
    }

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
        BadRequest(String message) {
            super(message);
        }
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

    private FingerprintTemplate template(Path path) {
        if (templates.size() > MAX_CACHE) templates.clear();

        return templates.computeIfAbsent(path.toString(), _ -> {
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
                    quote(l.dir()), quote(l.family()), l.value()));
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

    private void serveMatch(HttpExchange ex) throws IOException {
        Map<String, String> q = query(ex.getRequestURI());
        Level l = level(q.getOrDefault("level", ""));
        Path pa = sample(q, "").path(dataDir, l.dir());
        Path pb = sample(q, "b").path(dataDir, l.dir());

        if (!Files.isRegularFile(pa) || !Files.isRegularFile(pb)) {
            sendJson(ex, 404, "{\"error\":\"Image missing at this level\"}");
            return;
        }

        Built a = buildWithMinutiae(pa);
        Built b = buildWithMinutiae(pb);

        double score;
        JsonNode pairing;
        try (Capture cap = new Capture(Set.of("best-pairing"))) {
            score = new FingerprintMatcher(a.template()).match(b.template());
            pairing = cap.data.get("best-pairing");
        }

        if (!dumped && pairing != null) {
            dumped = true;
            String m = String.valueOf(a.minutiae());
            logger.info("minutiae sample: {}", m.length() > 400 ? m.substring(0, 400) + "..." : m);
        }

        ObjectNode out = JSON.createObjectNode();
        out.put("score", score);
        ArrayNode pairs = out.putArray("pairs");

        if (pairing != null) {
            for (int[] p : pairsOf(pairing)) {
                ObjectNode pair = pairs.addObject();
                pair.set("a", point(a.minutiae(), p[0]));
                pair.set("b", point(b.minutiae(), p[1]));
            }
        }
        sendJson(ex, 200, JSON.writeValueAsString(out));
    }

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
                logger.error("An error occurred while processing the request", e);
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
        server.createContext("/api/match", guarded(this::serveMatch));
        server.setExecutor(Executors.newFixedThreadPool(8));
        server.start();

        System.out.printf("Demo running at http://localhost:%d  (%d levels found under %s)%n",
                port, levels.size(), dataDir.toAbsolutePath());
        if (levels.isEmpty()) {
            System.out.println("Warning: no CASIA-* folders found. Run the server from the project root.");
        }
    }

    private static class Capture extends FingerprintTransparency {
        private final Set<String> wanted;
        final Map<String, JsonNode> data = new HashMap<>();

        Capture(Set<String> wanted) { this.wanted = wanted; }

        @Override
        public boolean accepts(String key) { return wanted.contains(key); }

        @Override
        public void take(String key, String mime, byte[] bytes) {
            try {
                ObjectMapper m = mime != null && mime.contains("json") ? JSON : CBOR;
                data.put(key, m.readTree(bytes));
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        }
    }

    private record Built(FingerprintTemplate template, JsonNode minutiae) {}

    // Uncached on purpose: minutiae are only emitted while the template is being built.
    private Built buildWithMinutiae(Path path) throws IOException {
        byte[] bytes = Files.readAllBytes(path);
        try (Capture cap = new Capture(Set.of("shuffled-minutiae"))) {
            FingerprintTemplate t = new FingerprintTemplate(
                    new FingerprintImage(bytes, new FingerprintImageOptions().dpi(DPI)));
            return new Built(t, cap.data.get("shuffled-minutiae"));
        }
    }

    private static List<int[]> pairsOf(JsonNode pairing) {
        List<int[]> out = new ArrayList<>();
        JsonNode root = pairing.path("root");
        out.add(new int[]{root.path("probe").asInt(), root.path("candidate").asInt()});
        for (JsonNode edge : pairing.path("tree")) {
            out.add(new int[]{edge.path("probeTo").asInt(), edge.path("candidateTo").asInt()});
        }
        return out;
    }

    private static ObjectNode point(JsonNode template, int index) {
        JsonNode m = template.path("minutiae").path(index);
        JsonNode pos = m.path("position");
        if (pos.isMissingNode()) {
            throw new IllegalStateException("No minutia at index " + index);
        }
        double scale = DPI / SOURCEAFIS_DPI;
        ObjectNode o = JSON.createObjectNode();
        o.put("x", pos.get("x").asDouble() * scale);
        o.put("y", pos.get("y").asDouble() * scale);
        o.put("type", m.path("type").asText());
        return o;
    }

    static void main(String[] args) throws Exception {
        int port = 8080;
        Path data = Path.of("data");

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--port" -> port = Integer.parseInt(args[++i]);
                case "--data" -> data = Path.of(args[++i]);
                default -> throw new IllegalArgumentException("Unknown option: " + args[i]);
            }
        }

        new DemoServer(data).start(port);
    }
}
