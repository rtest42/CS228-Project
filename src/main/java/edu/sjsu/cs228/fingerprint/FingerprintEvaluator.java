package edu.sjsu.cs228.fingerprint;

import com.machinezoo.sourceafis.FingerprintMatcher;
import com.machinezoo.sourceafis.FingerprintTemplate;
import me.tongfei.progressbar.ConsoleProgressBarConsumer;
import me.tongfei.progressbar.ProgressBar;
import me.tongfei.progressbar.ProgressBarStyle;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.*;
import java.util.*;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Evaluates fingerprint recognition performance using templates stored
 * in a PostgreSQL database.
 * <p>
 * Fingerprint templates are loaded from a specified dataset and compared
 * against one another using SourceAFIS. Matching scores are separated
 * into genuine and impostor distributions based on fingerprint identity.
 * <p>
 * The class supports calculating score histograms, evaluating matching
 * performance at different thresholds, estimating the Equal Error Rate
 * (EER), and exporting histogram data to a CSV file.
 */
public class FingerprintEvaluator {

    /**
     * Number of integer score buckets used to store fingerprint matching
     * scores, covering values from 0 through 2000.
     * Scores exceeding the maximum bucket are placed in the final bucket.
     */
    private static final int BUCKETS = 2001; // integer score buckets 0..2000 (higher scores clamp)

    // Loaded fingerprint templates used for matching
    private final FingerprintTemplate[] templates;

    // Identity identifier associated with each fingerprint template
    private final int[] identity; // same value => same finger (genuine pair)

    /**
     * Loads fingerprint templates from a PostgreSQL database for the
     * specified dataset.
     * <p>
     * Only subjects with identifiers below 100 are included to limit
     * the number of fingerprint comparisons. Templates are grouped by
     * dataset, subject, and finger identifiers to determine whether
     * comparisons are classified as genuine or impostor.
     * <p>
     * Database records are fetched using cursor-based retrieval, and
     * the resulting fingerprint templates are deserialized in parallel.
     *
     * @param jdbcUrl the JDBC connection URL for the PostgreSQL database
     * @param user the database username
     * @param password the database password
     * @param datasetName the name of the fingerprint dataset to evaluate
     * @throws SQLException if a database access error occurs
     * @throws IllegalStateException if no fingerprint templates are found
     *                               for the specified dataset
     */
    public FingerprintEvaluator(String jdbcUrl, String user, String password, String datasetName) throws SQLException {
        List<byte[]> blobs = new ArrayList<>();
        List<Integer> ids = new ArrayList<>();
        Map<String, Integer> identityMap = new HashMap<>();

        // subject_id < '100' to limit to 100 subjects instead of the entire 500
        // cuts execution time by 5^2=25x
        String sql = """
                SELECT dataset, subject_id, finger_id, template
                FROM fingerprints
                WHERE dataset = ? AND subject_id < '100'
                ORDER BY subject_id, finger_id, impression
                """;

        try (Connection conn = DriverManager.getConnection(jdbcUrl, user, password)) {
            conn.setAutoCommit(false); // required for cursor-based fetching in PostgreSQL
            try (PreparedStatement st = conn.prepareStatement(sql, ResultSet.TYPE_FORWARD_ONLY, ResultSet.CONCUR_READ_ONLY)) {
                st.setFetchSize(1000);
                st.setString(1, datasetName);
                try (ResultSet rs = st.executeQuery()) {
                    while (rs.next()) {
                        String key = rs.getString(1) + "|" + rs.getString(2) + "|" + rs.getString(3);
                        ids.add(identityMap.computeIfAbsent(key, _ -> identityMap.size()));
                        blobs.add(rs.getBytes(4));
                    }
                }
            }
        }

        if (blobs.isEmpty()) {
            throw new IllegalStateException("No templates found for dataset: " + datasetName);
        }

        this.identity = ids.stream().mapToInt(Integer::intValue).toArray();
        this.templates = blobs.parallelStream()
                .map(FingerprintTemplate::new)   // deserialize
                .toArray(FingerprintTemplate[]::new);

        System.out.printf("[%s] Loaded %d templates, %d distinct fingers.%n", datasetName, templates.length, identityMap.size());
    }

    /**
     * Stores the genuine and impostor fingerprint matching score histograms.
     * <p>
     * Each array contains the number of comparison scores assigned to
     * each integer score bucket from 0 through 2000.
     *
     * @param genuine histogram containing scores from comparisons
     *                between impressions of the same finger
     * @param impostor histogram containing scores from comparisons
     *                 between different fingers
     */
    public record Histograms(long[] genuine, long[] impostor) {
    }

    /**
     * Compares every unique pair of loaded fingerprint templates and
     * calculates separate score histograms for genuine and impostor pairs.
     * <p>
     * Comparisons are distributed across multiple worker threads based
     * on the number of available processors. Genuine comparisons are
     * identified using the stored fingerprint identity values, while
     * comparisons between different identities are classified as impostor.
     * <p>
     * Matching scores are converted to integer buckets and scores above
     * the maximum bucket are clamped to the final bucket. Local histograms
     * are maintained by each worker thread and combined after all
     * comparisons are completed.
     *
     * @return a {@code Histograms} record containing genuine and impostor
     *         matching score distributions
     * @throws Exception if a worker thread encounters an error during
     *                   fingerprint matching or execution
     */
    public Histograms computeScoreHistograms() throws Exception {
        int n = templates.length;
        int threads = Runtime.getRuntime().availableProcessors();
        AtomicInteger nextRow = new AtomicInteger();
        long[][] genLocal = new long[threads][BUCKETS];
        long[][] impLocal = new long[threads][BUCKETS];

        long totalPairs = (long) n * (n - 1) / 2;

        try (ProgressBar pb = ProgressBar.builder()
                .setTaskName("Matching fingerprints")
                .setInitialMax(totalPairs)
                .setMaxRenderedLength(128)
                .setConsumer(new ConsoleProgressBarConsumer(System.err))
                .setStyle(ProgressBarStyle.UNICODE_BLOCK)
                .build();
             ExecutorService pool = Executors.newFixedThreadPool(threads)) {

            List<Future<?>> futures = new ArrayList<>();
            for (int t = 0; t < threads; t++) {
                final long[] g = genLocal[t], m = impLocal[t];
                futures.add(pool.submit(() -> {
                    int i;
                    while ((i = nextRow.getAndIncrement()) < n - 1) {
                        FingerprintMatcher matcher = new FingerprintMatcher(templates[i]);
                        for (int j = i + 1; j < n; j++) {
                            int bucket = (int) Math.min(matcher.match(templates[j]), BUCKETS - 1);
                            if (identity[i] == identity[j]) g[bucket]++;
                            else m[bucket]++;
                        }
                        synchronized (pb) {
                            pb.stepBy(n - 1 - i);
                        }
                    }
                }));
            }
            for (Future<?> f : futures) f.get(); // propagates worker exceptions
        }

        long[] gen = new long[BUCKETS], imp = new long[BUCKETS];
        for (int t = 0; t < threads; t++)
            for (int b = 0; b < BUCKETS; b++) {
                gen[b] += genLocal[t][b];
                imp[b] += impLocal[t][b];
            }
        return new Histograms(gen, imp);
    }

    /**
     * Calculates and prints a confusion matrix for a specified matching
     * score threshold.
     * <p>
     * A comparison is classified as a match when its score is greater
     * than or equal to the threshold. Genuine and impostor comparisons
     * are used to calculate true positives, false negatives, false
     * positives, and true negatives.
     * <p>
     * The method also reports the False Match Rate (FMR), False Non-Match
     * Rate (FNMR), and True Positive Rate (TPR).
     *
     * @param h the genuine and impostor score histograms
     * @param threshold the minimum matching score required to classify
     *                  a comparison as a match
     */
    public static void printConfusionMatrix(Histograms h, int threshold) {
        long tp = 0, fn = 0, fp = 0, tn = 0;
        for (int b = 0; b < BUCKETS; b++) {
            if (b >= threshold) {
                tp += h.genuine()[b];
                fp += h.impostor()[b];
            } else {
                fn += h.genuine()[b];
                tn += h.impostor()[b];
            }
        }
        double fmr = fp / (double) (fp + tn);   // false match rate
        double fnmr = fn / (double) (fn + tp);   // false non-match rate

        System.out.printf("%nThreshold = %d (match if score >= threshold)%n", threshold);
        System.out.println("+----------------------+------------------+---------------------+");
        System.out.printf("| %-20s | %16s | %19s |%n", "", "Predicted match", "Predicted non-match");
        System.out.println("+----------------------+------------------+---------------------+");
        System.out.printf("| %-20s | %,16d | %,19d |%n", "Actual genuine", tp, fn);
        System.out.printf("| %-20s | %,16d | %,19d |%n", "Actual impostor", fp, tn);
        System.out.println("+----------------------+------------------+---------------------+");
        System.out.printf("FMR  = %.4f%%  |  FNMR = %.4f%%  |  TPR = %.4f%%%n", fmr * 100, fnmr * 100, (1 - fnmr) * 100);
    }

    /**
     * Estimates the Equal Error Rate (EER) by evaluating the genuine
     * and impostor score distributions across all possible thresholds.
     * <p>
     * EER represents the approximate operating point where the False
     * Match Rate (FMR) and False Non-Match Rate (FNMR) are equal.
     * The method selects the threshold that produces the smallest
     * absolute difference between the two rates.
     * <p>
     * The estimated EER and its corresponding threshold are printed
     * to the console.
     *
     * @param h the genuine and impostor score histograms used for evaluation
     */
    public static void printEer(Histograms h) {
        long totalG = Arrays.stream(h.genuine()).sum();
        long totalI = Arrays.stream(h.impostor()).sum();
        System.out.printf("Genuine pairs: %,d   Impostor pairs: %,d%n", totalG, totalI);

        long gBelow = 0, iBelow = 0;
        double bestGap = Double.MAX_VALUE, eer = 0;
        int eerT = 0;
        for (int t = 0; t < BUCKETS; t++) {
            // at threshold t: below = buckets < t
            double fnmr = gBelow / (double) totalG;
            double fmr = (totalI - iBelow) / (double) totalI;
            if (Math.abs(fmr - fnmr) < bestGap) {
                bestGap = Math.abs(fmr - fnmr);
                eer = (fmr + fnmr) / 2;
                eerT = t;
            }
            gBelow += h.genuine()[t];
            iBelow += h.impostor()[t];
        }
        System.out.printf("EER ≈ %.4f%% at threshold %d%n", eer * 100, eerT);
    }

    /**
     * Saves genuine and impostor score histograms to a CSV file.
     * <p>
     * The output contains three columns: score, genuine, and impostor.
     * Only score buckets containing at least one comparison are written.
     * Parent directories are created automatically if they do not exist.
     *
     * @param h the genuine and impostor score histograms to export
     * @param file the destination of the CSV file path
     * @throws IOException if an I/O error occurs while creating directories
     *                     or writing the CSV file
     */
    static void saveHistograms(Histograms h, Path file) throws IOException {
        Files.createDirectories(file.toAbsolutePath().getParent());
        try (BufferedWriter w = Files.newBufferedWriter(file)) {
            w.write("score,genuine,impostor\n");
            for (int b = 0; b < BUCKETS; b++)
                if (h.genuine()[b] != 0 || h.impostor()[b] != 0)
                    w.write(b + "," + h.genuine()[b] + "," + h.impostor()[b] + "\n");
        }
    }

    /**
     * Loads database configuration, evaluates fingerprint matching
     * performance for the selected dataset, and exports the resulting
     * score histograms.
     * <p>
     * The dataset name can be provided as the first command-line argument.
     * If no argument is provided, {@code CASIA-FingerprintV5} is used.
     * <p>
     * After computing the score histograms, the method estimates the EER,
     * prints confusion matrices for several matching thresholds, and
     * saves the histograms to a CSV file in the "results" directory.
     *
     * @param args optional command-line arguments specifying the dataset name
     * @throws Exception if database access, fingerprint matching, or
     *                   file operations fail
     */
    static void main(String[] args) throws Exception {
        DatabaseConfig db = DatabaseConfig.fromEnvironment();

        String dataset = args.length > 0 ? args[0] : "CASIA-FingerprintV5";

        var eval = new FingerprintEvaluator(
                db.jdbcUrl(),
                db.user(),
                db.password(),
                dataset
        );

        Histograms h = eval.computeScoreHistograms();

        printEer(h);
        printConfusionMatrix(h, 40); // SourceAFIS docs: 40 ≈ 0.01% FMR
        printConfusionMatrix(h, 30);
        printConfusionMatrix(h, 60);

        saveHistograms(h, Path.of("results", dataset + ".csv"));
    }
}
