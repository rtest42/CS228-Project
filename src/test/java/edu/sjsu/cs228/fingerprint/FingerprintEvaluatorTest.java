package edu.sjsu.cs228.fingerprint;

import io.github.cdimascio.dotenv.Dotenv;
import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class FingerprintEvaluatorTest {

    private static final String DATASET_PREFIX = "Synthetic-";

    private static final Dotenv DOTENV = Dotenv.configure()
            .ignoreIfMissing()
            .load();

    private static List<String> getDatasets(
            String jdbcUrl,
            String user,
            String password
    ) throws Exception {

        String sql = """
                SELECT DISTINCT dataset
                FROM fingerprints
                WHERE dataset LIKE ?
                ORDER BY dataset
                """;

        try (Connection conn =
                     DriverManager.getConnection(jdbcUrl, user, password);
             PreparedStatement ps = conn.prepareStatement(sql)) {

            ps.setString(1, DATASET_PREFIX + "%");

            try (ResultSet rs = ps.executeQuery()) {
                List<String> datasets = new ArrayList<>();

                while (rs.next()) {
                    datasets.add(rs.getString("dataset"));
                }

                return datasets;
            }
        }
    }

    @Test
    void testFingerprintEvaluation() throws Exception {

        String host = env("DB_HOST", "localhost");
        String port = env("DB_PORT", "5432");
        String database = env("DB_NAME", "fingerprints");
        String user = env("DB_USER", "postgres");
        String password = env("DB_PASSWORD", "postgres");

        String jdbcUrl =
                "jdbc:postgresql://" + host + ":" + port + "/" + database;

        List<String> datasets =
                getDatasets(jdbcUrl, user, password);

        assertFalse(datasets.isEmpty(), "No synthetic datasets found.");

        for (String dataset : datasets) {

            System.out.println("\nEvaluating dataset: " + dataset);

            FingerprintEvaluator evaluator =
                    new FingerprintEvaluator(
                            jdbcUrl, user, password, dataset
                    );

            FingerprintEvaluator.Histograms histograms =
                    evaluator.computeScoreHistograms();

            assertNotNull(histograms);
            assertNotNull(histograms.genuine());
            assertNotNull(histograms.impostor());

            assertEquals(2001, histograms.genuine().length);
            assertEquals(2001, histograms.impostor().length);

            long genuinePairs =
                    Arrays.stream(histograms.genuine()).sum();

            long impostorPairs =
                    Arrays.stream(histograms.impostor()).sum();

            assertTrue(genuinePairs > 0,
                    "No genuine comparisons for " + dataset);

            assertTrue(impostorPairs > 0,
                    "No impostor comparisons for " + dataset);

            long totalPairs = genuinePairs + impostorPairs;

            System.out.printf(
                    "Evaluated %d pairs (%d genuine, %d impostor).%n",
                    totalPairs, genuinePairs, impostorPairs
            );

            FingerprintEvaluator.printEer(histograms);
            FingerprintEvaluator.printConfusionMatrix(histograms, 40);

            FingerprintEvaluator.saveHistograms(
                    histograms,
                    Path.of("target/results", dataset + ".csv")
            );
        }
    }

    private static String env(String key, String fallback) {
        String value = System.getenv(key);

        if (value != null && !value.isBlank()) {
            return value;
        }

        return DOTENV.get(key, fallback);
    }
}