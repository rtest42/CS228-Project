
package edu.sjsu.cs228.fingerprint;

import com.machinezoo.sourceafis.FingerprintTemplate;
import io.github.cdimascio.dotenv.Dotenv;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.util.Arrays;
import java.util.Set;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

class FingerprintImporterTest {

    private static final Path SOURCE =
            Path.of("target/test-degraded");

    private static final double DPI = 512;

    private static final Set<String> EXTENSIONS =
            Set.of("png", "tif", "tiff");

    private static final String FILENAME_PATTERN =
            "(?:.*/)?(?<subject>\\d{3})_" +
                    "(?<finger>[LR]\\d)_" +
                    "(?<impression>\\d+)\\.(png|tif|tiff)$";

    private static final Pattern IMAGE_PATTERN =
            Pattern.compile(FILENAME_PATTERN, Pattern.CASE_INSENSITIVE);

    private static final Dotenv DOTENV = Dotenv.configure()
            .ignoreIfMissing()
            .load();

    @Test
    void testFingerprintImport() throws Exception {

        // PostgreSQL configuration
        String host = env("DB_HOST", "localhost");
        String port = env("DB_PORT", "5432");
        String database = env("DB_NAME", "fingerprints");
        String user = env("DB_USER", "postgres");
        String password = env("DB_PASSWORD", "postgres");

        String jdbcUrl =
                "jdbc:postgresql://" + host + ":" + port + "/" + database
                        + "?reWriteBatchedInserts=true";

        assertTrue(Files.isDirectory(SOURCE),
                "Degraded image directory does not exist. Run DegradeExperiment first.");

        FingerprintImporter importer =
                new FingerprintImporter(jdbcUrl, user, password);

        var metadataParser = importer.createRegexParser(FILENAME_PATTERN);

        try (Stream<Path> directories = Files.list(SOURCE)) {

            var variants = directories
                    .filter(Files::isDirectory)
                    .sorted()
                    .toList();

            assertFalse(variants.isEmpty(),
                    "No degradation datasets found.");

            for (Path variant : variants) {

                String datasetName =
                        "Synthetic-" + variant.getFileName();

                long expectedCount;

                try (Stream<Path> files = Files.walk(variant)) {
                    expectedCount = files
                            .filter(Files::isRegularFile)
                            .filter(FingerprintImporterTest::isSupportedImage)
                            .count();
                }

                assertTrue(expectedCount > 0,
                        "No images found in " + variant);

                // Validate filename metadata before importing
                validateMetadata(variant, metadataParser);

                var config = new FingerprintImporter.DatasetConfig(
                        datasetName,
                        variant.toAbsolutePath().normalize(),
                        DPI,
                        EXTENSIONS,
                        metadataParser
                );

                // Import images and extract SourceAFIS templates
                importer.importDataset(config);

                // Verify PostgreSQL records
                long actualCount = countRecords(
                        jdbcUrl, user, password, datasetName
                );

                assertEquals(expectedCount, actualCount,
                        "Incorrect number of imported records for " + datasetName);

                // Verify that a stored template can be deserialized
                byte[] templateBytes = getFirstTemplate(
                        jdbcUrl, user, password, datasetName
                );

                assertNotNull(templateBytes);
                assertTrue(templateBytes.length > 0);

                FingerprintTemplate template =
                        new FingerprintTemplate(templateBytes);

                assertNotNull(template);

                System.out.printf(
                        "%s: successfully imported %d templates.%n",
                        datasetName, actualCount
                );
            }
        }
    }

    private static void validateMetadata(
            Path root,
            java.util.function.Function<Path,
                    FingerprintImporter.FingerprintMetadata> parser
    ) throws Exception {

        try (Stream<Path> files = Files.walk(root)) {
            files.filter(Files::isRegularFile)
                    .filter(FingerprintImporterTest::isSupportedImage)
                    .forEach(file -> {
                        Path relative = root.relativize(file);

                        var metadata = parser.apply(relative);

                        assertNotNull(metadata.subjectId());
                        assertNotNull(metadata.fingerId());
                        assertTrue(metadata.impression() > 0);
                    });
        }
    }

    private static boolean isSupportedImage(Path path) {
        String name = path.getFileName()
                .toString()
                .toLowerCase();

        return EXTENSIONS.stream()
                .anyMatch(ext -> name.endsWith("." + ext));
    }

    private static long countRecords(
            String jdbcUrl,
            String user,
            String password,
            String dataset
    ) throws Exception {

        String sql = """
                SELECT COUNT(*)
                FROM fingerprints
                WHERE dataset = ?
                """;

        try (Connection conn =
                     DriverManager.getConnection(jdbcUrl, user, password);
             PreparedStatement ps = conn.prepareStatement(sql)) {

            ps.setString(1, dataset);

            try (ResultSet rs = ps.executeQuery()) {
                rs.next();
                return rs.getLong(1);
            }
        }
    }

    private static byte[] getFirstTemplate(
            String jdbcUrl,
            String user,
            String password,
            String dataset
    ) throws Exception {

        String sql = """
                SELECT template
                FROM fingerprints
                WHERE dataset = ?
                ORDER BY subject_id, finger_id, impression
                LIMIT 1
                """;

        try (Connection conn =
                     DriverManager.getConnection(jdbcUrl, user, password);
             PreparedStatement ps = conn.prepareStatement(sql)) {

            ps.setString(1, dataset);

            try (ResultSet rs = ps.executeQuery()) {
                assertTrue(rs.next(), "No templates found in database.");
                return rs.getBytes(1);
            }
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
