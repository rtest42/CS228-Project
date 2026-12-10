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
 * Provides a local web server for comparing fingerprint images across
 * different image degradation levels using the SourceAFIS library.
 * <p>
 * The server allows users to select two fingerprint samples by
 * subject, hand, finger, and impression. It calculates fingerprint
 * matching scores and provides information about corresponding
 * fingerprint minutiae.
 * <p>
 * The server automatically discovers available fingerprint
 * degradation datasets under the configured data directory.
 * <p>
 * The server binds to the loopback address (127.0.0.1) and provides
 * endpoints for displaying the demo page, retrieving available
 * degradation levels, loading fingerprint images, and evaluating
 * fingerprint matches.
 * <p>
 * Run the server from the project root:
 * {@code java -cp "target/classes;target/dependency/*"
 * edu.sjsu.cs228.fingerprint.DemoServer}
 *
 * @see FingerprintImporter
 * @see FingerprintEvaluator
 */
public class DemoServer {
    private static final double DPI = 512.0; // Same value used by the importer
    private static final String CLEAN_DIR = "CASIA-FingerprintV5(BMP)"; // Directory containing original images
    private static final Pattern DEGRADED = Pattern.compile("CASIA-(crop|rwin|blur|noise)([0-9]+(?:\\.[0-9]+)?)");
    private static final List<String> FAMILY_ORDER = List.of("clean", "crop", "rwin", "blur", "noise");
    private static final int MAX_CACHE = 4000; // Max templates retained in cache
    private static final Logger logger = LoggerFactory.getLogger(DemoServer.class);

    private static final ObjectMapper JSON = new ObjectMapper();
    private static final ObjectMapper CBOR = new ObjectMapper(new CBORFactory());
    private static final double SOURCEAFIS_DPI = 500.0;
    private static volatile boolean dumped = false;

    /**
     * Represents an available fingerprint image degradation level.
     *
     * @param dir the directory containing the degraded fingerprint images
     * @param family the degradation method, such as crop, rwin (random window), blur, or noise
     * @param value the numerical degradation value
     */
    private record Level(String dir, String family, double value) {
    }

    /**
     * Represents a fingerprint sample identified by its subject,
     * hand, finger, and impression number.
     *
     * @param subject the subject identifier
     * @param hand the hand containing the fingerprint ('L' or 'R')
     * @param finger the finger identifier
     * @param impression the fingerprint impression number
     */
    private record Sample(int subject, char hand, int finger, int impression) {
        /**
         * Constructs the file path for this fingerprint sample at a
         * specified degradation level.
         *
         * @param dataDir the root directory containing the datasets
         * @param levelDir the directory corresponding to the degradation level
         * @return the path to the fingerprint image
         */
        Path path(Path dataDir, String levelDir) {
            String name = String.format("%03d_%c%d_%d.bmp", subject, hand, finger, impression);
            return dataDir.resolve(levelDir)
                    .resolve(String.format("%03d", subject))
                    .resolve(String.valueOf(hand))
                    .resolve(name);
        }
    }

    /**
     * Represents an invalid client request, such as missing parameters
     * or fingerprint identifiers outside their permitted ranges.
     */
    private static class BadRequest extends RuntimeException {
        BadRequest(String message) {
            super(message);
        }
    }

    /**
     * Functional interface for handling HTTP requests.
     * <p>
     * Allows request handlers to throw exceptions that are handled
     * by the server's guarded request-processing mechanism.
     */
    @FunctionalInterface
    private interface Handler {
        /**
         * Processes an HTTP exchange.
         *
         * @param exchange the HTTP request and response exchange
         * @throws Exception if request processing fails
         */
        void handle(HttpExchange exchange) throws Exception;
    }

    private final Path dataDir;
    private final List<Level> levels;

    // Cache of generated fingerprint templates indexed by image path
    private final Map<String, FingerprintTemplate> templates = new ConcurrentHashMap<>();

    /**
     * Creates a demo server using the specified fingerprint data directory.
     * <p>
     * Available fingerprint degradation levels are discovered
     * automatically during initialization.
     *
     * @param dataDir the root directory containing fingerprint datasets
     * @throws IOException if the dataset directory cannot be accessed
     */
    public DemoServer(Path dataDir) throws IOException {
        this.dataDir = dataDir;
        this.levels = scanLevels(dataDir);
    }

    /**
     * Discovers available fingerprint degradation levels under the
     * specified data directory.
     * <p>
     * The clean dataset is included if present. Degraded datasets
     * are identified using their directory names and the configured
     * degradation naming pattern.
     * <p>
     * Results are sorted by degradation family and severity,
     * placing milder degradation levels before stronger ones.
     *
     * @param dataDir the root directory containing fingerprint datasets
     * @return a sorted list of discovered degradation levels
     * @throws IOException if the directory cannot be accessed
     */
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

    /**
     * Finds a degradation level using its directory name.
     *
     * @param dir the degradation directory name
     * @return the matching degradation level
     * @throws BadRequest if the specified level does not exist
     */
    private Level level(String dir) {
        return levels.stream()
                .filter(l -> l.dir().equals(dir))
                .findFirst()
                .orElseThrow(() -> new BadRequest("Unknown level: " + dir));
    }

    /**
     * Constructs a query parameter name by combining an optional prefix
     * with a capitalized parameter name.
     *
     * @param prefix the parameter prefix, or an empty string
     * @param name the parameter name
     * @return the formatted parameter name
     */
    private static String key(String prefix, String name) {
        return prefix.isEmpty() ? name :
                prefix + Character.toUpperCase(name.charAt(0)) + name.substring(1);
    }

    /**
     * Extracts and validates a fingerprint sample from HTTP query parameters.
     *
     * @param query the HTTP query parameters
     * @param prefix the parameter prefix used to distinguish samples
     * @return the validated fingerprint sample
     * @throws BadRequest if a parameter is missing, malformed, or outside
     *                    its permitted range
     */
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

    /**
     * Parses the query string of a URI into a map of parameter names
     * and their corresponding values.
     *
     * @param uri the request URI containing the query string
     * @return a map containing the decoded query parameters
     */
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

    /**
     * Loads a fingerprint image and generates its SourceAFIS template.
     * <p>
     * Generated templates are cached to avoid repeatedly processing
     * the same fingerprint image. The cache is cleared when its size
     * exceeds the configured maximum.
     *
     * @param path the path to the fingerprint image
     * @return the generated or cached fingerprint template
     * @throws UncheckedIOException if the image cannot be read
     */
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

    /**
     * Evaluates two fingerprint samples across all discovered degradation levels.
     * <p>
     * For each degradation level, the corresponding images are loaded
     * and compared using SourceAFIS. Missing images are reported rather
     * than compared.
     * <p>
     * The relationship between the two samples is classified as:
     * <ul>
     *     <li>{@code identical}: same finger and same impression</li>
     *     <li>{@code genuine}: same finger but different impressions</li>
     *     <li>{@code impostor}: different fingers</li>
     * </ul>
     *
     * @param a the first fingerprint sample
     * @param b the second fingerprint sample
     * @return a JSON string containing the relationship classification
     *         and matching scores for each degradation level
     */
    private String evaluate(Sample a, Sample b) {
        boolean sameFinger = a.subject() == b.subject() &&
                a.hand() == b.hand() &&
                a.finger() == b.finger();
        String truth = !sameFinger ? "impostor" :
                (a.impression() == b.impression() ? "identical" : "genuine");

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

    /**
     * Serves the main HTML page of the fingerprint comparison demo.
     * Only the root path and {@code /index.html} are accepted.
     *
     * @param ex the HTTP exchange
     * @throws IOException if the page cannot be read or sent
     */
    private void servePage(HttpExchange ex) throws IOException {
        String path = ex.getRequestURI().getPath();

        if (!path.equals("/") && !path.equals("/index.html")) {
            send(ex, 404, "text/plain; charset=utf-8", "Not found".getBytes(StandardCharsets.UTF_8));
            return;
        }

        try (var input = getClass().getClassLoader().getResourceAsStream("public/index.html")) {
            if (input == null) {
                send(ex, 404, "text/plain; charset=utf-8",
                        "Page not found: public/index.html".getBytes(StandardCharsets.UTF_8));
                return;
            }

            send(ex, 200, "text/html; charset=utf-8", input.readAllBytes());
        }
    }

    /**
     * Returns the discovered fingerprint degradation levels as JSON.
     *
     * @param ex the HTTP exchange
     * @throws IOException if the response cannot be sent
     */
    private void serveLevels(HttpExchange ex) throws IOException {
        List<String> items = new ArrayList<>();
        for (Level l : levels) {
            items.add(String.format(Locale.ROOT, "{\"dir\":%s,\"family\":%s,\"value\":%s}",
                    quote(l.dir()), quote(l.family()), l.value()));
        }
        sendJson(ex, 200, "[" + String.join(",", items) + "]");
    }

    /**
     * Loads and serves a fingerprint image as a PNG response.
     * The requested image is identified through its degradation level
     * and fingerprint sample parameters.
     *
     * @param ex the HTTP exchange
     * @throws IOException if the image cannot be read, decoded, or sent
     * @throws BadRequest if the requested degradation level or sample
     *                     parameters are invalid
     */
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

    /**
     * Evaluates two fingerprint samples across all available degradation
     * levels and returns their matching results as JSON.
     *
     * @param ex the HTTP exchange
     * @throws IOException if the response cannot be sent
     */
    private void serveEvaluate(HttpExchange ex) throws IOException {
        Map<String, String> q = query(ex.getRequestURI());
        sendJson(ex, 200, evaluate(sample(q, ""), sample(q, "b")));
    }

    /**
     * Compares two fingerprint images at a specified degradation level.
     * <p>
     * In addition to calculating the SourceAFIS matching score, this
     * method captures fingerprint minutiae and their corresponding
     * pairings for visualization.
     *
     * @param ex the HTTP exchange
     * @throws IOException if fingerprint images cannot be read or the
     *                     response cannot be sent
     */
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

    /**
     * Wraps an HTTP request handler with common request validation
     * and exception handling.
     * <p>
     * Only GET requests are accepted. Invalid requests receive
     * a 400 response, while unexpected errors receive a 500 response.
     *
     * @param handler the request handler to execute
     * @return an HTTP handler with centralized error handling
     */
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

    /**
     * Sends an HTTP response with the specified status, content type,
     * and response body.
     *
     * @param ex the HTTP exchange
     * @param status the HTTP response status code
     * @param type the response content type
     * @param body the response body
     * @throws IOException if the response cannot be sent
     */
    private static void send(HttpExchange ex, int status, String type, byte[] body) throws IOException {
        ex.getResponseHeaders().set("Content-Type", type);
        ex.sendResponseHeaders(status, body.length == 0 ? -1 : body.length);
        if (body.length > 0) {
            try (OutputStream os = ex.getResponseBody()) {
                os.write(body);
            }
        }
    }

    /**
     * Sends a JSON response with the specified HTTP status code.
     *
     * @param ex the HTTP exchange
     * @param status the HTTP response status code
     * @param json the JSON response body
     * @throws IOException if the response cannot be sent
     */
    private static void sendJson(HttpExchange ex, int status, String json) throws IOException {
        send(ex, status, "application/json; charset=utf-8", json.getBytes(StandardCharsets.UTF_8));
    }

    /**
     * Escapes backslashes and quotation marks in a string so that it
     * can be safely included as a JSON string value.
     *
     * @param s the string to escape
     * @return the escaped string enclosed in quotation marks
     */
    private static String quote(String s) {
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }

    /**
     * Starts the local HTTP server on the specified port.
     * <p>
     * Registers endpoints for the demo page, available degradation
     * levels, fingerprint images, fingerprint evaluation, and minutiae
     * matching visualization.
     * <p>
     * The server uses a fixed thread pool to handle incoming requests
     * and binds to the loopback address.
     *
     * @param port the local port on which the server listens
     * @throws IOException if the server cannot be created or started
     */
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

    /**
     * Captures selected transparency data emitted during SourceAFIS
     * fingerprint processing.
     *
     * <p>Supports both JSON and CBOR serialization formats and stores
     * captured data as Jackson JSON nodes.
     */
    private static class Capture extends FingerprintTransparency {
        private final Set<String> wanted;
        final Map<String, JsonNode> data = new HashMap<>();

        Capture(Set<String> wanted) { this.wanted = wanted; }

        /**
         * Determines whether a transparency data item should be captured.
         *
         * @param key the transparency data key
         * @return true if the key is included in the requested set
         */
        @Override
        public boolean accepts(String key) { return wanted.contains(key); }

        /**
         * Deserializes and stores captured transparency data.
         * JSON data is parsed using the JSON mapper, while other supported
         * data formats are parsed using the CBOR mapper.
         *
         * @param key the transparency data key
         * @param mime the MIME type of the captured data
         * @param bytes the serialized data
         * @throws UncheckedIOException if the captured data cannot be parsed
         */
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

    /**
     * Stores a generated fingerprint template together with its
     * extracted minutiae information.
     *
     * @param template the generated SourceAFIS fingerprint template
     * @param minutiae the JSON representation of the fingerprint minutiae
     */
    private record Built(FingerprintTemplate template, JsonNode minutiae) {}

    /**
     * Builds a fingerprint template while capturing its minutiae data.
     * <p>
     * This method intentionally bypasses the template cache because
     * minutiae information is emitted during template construction.
     *
     * @param path the path to the fingerprint image
     * @return the generated template and its captured minutiae
     * @throws IOException if the fingerprint image cannot be read
     */
    private Built buildWithMinutiae(Path path) throws IOException {
        byte[] bytes = Files.readAllBytes(path);
        try (Capture cap = new Capture(Set.of("shuffled-minutiae"))) {
            FingerprintTemplate t = new FingerprintTemplate(
                    new FingerprintImage(bytes, new FingerprintImageOptions().dpi(DPI)));
            return new Built(t, cap.data.get("shuffled-minutiae"));
        }
    }

    /**
     * Extracts corresponding minutiae index pairs from SourceAFIS
     * matching transparency data.
     * <p>
     * Includes the root pairing and all additional pairings in
     * the matching tree.
     *
     * @param pairing the JSON representation of the matching pairings
     * @return a list of integer arrays containing corresponding minutiae
     *         indices from the probe and candidate fingerprints
     */
    private static List<int[]> pairsOf(JsonNode pairing) {
        List<int[]> out = new ArrayList<>();
        JsonNode root = pairing.path("root");
        out.add(new int[]{root.path("probe").asInt(), root.path("candidate").asInt()});
        for (JsonNode edge : pairing.path("tree")) {
            out.add(new int[]{edge.path("probeTo").asInt(), edge.path("candidateTo").asInt()});
        }
        return out;
    }

    /**
     * Converts a fingerprint minutia into a JSON object containing
     * its position and type.
     * <p>
     * The minutia coordinates are scaled from the SourceAFIS
     * coordinate resolution to the resolution used by this application.
     *
     * @param template the JSON representation of a fingerprint template
     * @param index the index of the minutia to retrieve
     * @return a JSON object containing the minutia's x-coordinate,
     *         y-coordinate, and type
     * @throws IllegalStateException if the specified minutia does not exist
     */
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

    /**
     * Starts the fingerprint comparison demo server.
     * <p>
     * Accepts optional command-line arguments to configure the
     * listening port and fingerprint data directory.
     * <ul>
     *     <li>{@code --port}: the server port (default: 8080)</li>
     *     <li>{@code --data}: the fingerprint data directory
     *         (default: data)</li>
     * </ul>
     *
     * @param args command-line arguments specifying server configuration
     * @throws Exception if server initialization or startup fails
     */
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
