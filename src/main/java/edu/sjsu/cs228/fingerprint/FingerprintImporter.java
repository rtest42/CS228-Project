package edu.sjsu.cs228.fingerprint;

import com.machinezoo.sourceafis.FingerprintImage;
import com.machinezoo.sourceafis.FingerprintImageOptions;
import com.machinezoo.sourceafis.FingerprintTemplate;
import me.tongfei.progressbar.ConsoleProgressBarConsumer;
import me.tongfei.progressbar.ProgressBar;
import me.tongfei.progressbar.ProgressBarStyle;

import javax.sql.DataSource;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.SQLException;
import java.util.*;
import java.util.function.Function;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.regex.PatternSyntaxException;
import java.util.stream.Collectors;
import java.util.stream.Stream;

/**
 * Imports fingerprint images into a PostgreSQL database by extracting
 * fingerprint templates using the SourceAFIS library.
 *
 * This class supports configurable datasets, image resolutions, file extensions,
 * and metadata extraction patterns. Fingerprint images are processed
 * in parallel, converted into serialized templates, and inserted into
 * the database using JDBC batch operations.
 *
 * Database connections can be provided through a connection pool,
 * JDBC credentials, or a custom connection supplier.
 */
public class FingerprintImporter {

    /**
     * Functional interface for supplying database connections. Allows the
     * importer to obtain database connections from different sources.
     */
    @FunctionalInterface
    public interface ConnectionSupplier {
        /**
         * Obtains a database connection.
         *
         * @return a database connection
         * @throws SQLException if a database connection cannot be established
         */
        Connection get() throws SQLException;
    }

    /**
     * Stores the configuration required to import a fingerprint dataset.
     *
     * @param datasetName the name used to identify the dataset in the database
     * @param rootDir the root directory containing the fingerprint images
     * @param dpi the resolution of the source fingerprint images
     * @param allowedExtensions the set of permitted file extensions,
     *                          excluding the leading period
     * @param metadataExtractor the function used to extract fingerprint
     *                          metadata from relative file paths
     */
    public record DatasetConfig(
            String datasetName,
            Path rootDir,
            double dpi,
            Set<String> allowedExtensions,
            Function<Path, FingerprintImporter.FingerprintMetadata> metadataExtractor) {
    }

    /**
     * Stores the identifying metadata associated with a fingerprint image.
     *
     * @param subjectId the identifier of the person associated with the fingerprint
     * @param fingerId the identifier of the finger being scanned
     * @param impression the impression number of the fingerprint image
     */
    public record FingerprintMetadata(
            String subjectId,
            String fingerId,
            int impression) {
    }

    /**
     * Represents a fingerprint record prepared for database insertion.
     *
     * @param dataset the dataset name
     * @param meta the fingerprint identification metadata
     * @param templateBytes the serialized SourceAFIS fingerprint template
     */
    private record FingerprintRecord(
            String dataset,
            FingerprintMetadata meta,
            byte[] templateBytes) {
    }

    // UPSERT on conflict. Changed from doing nothing when conflicts occur.
    private static final String INSERT_SQL = """
            INSERT INTO fingerprints (dataset, subject_id, finger_id, impression, template)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT (dataset, subject_id, finger_id, impression) DO UPDATE SET template = EXCLUDED.template
            """;

    private final ConnectionSupplier connectionSupplier;
    private final int batchSize;
    private static final int DEFAULT_BATCH_SIZE = 512;

    /**
     * Creates an importer using a DataSource for database connections.
     * <p>
     * This constructor is suitable for applications using connection
     * pools, such as HikariCP.
     *
     * @param dataSource the data source used to obtain database connections
     */
    public FingerprintImporter(DataSource dataSource) {
        this(dataSource::getConnection, DEFAULT_BATCH_SIZE);
    }

    /**
     * Creates an importer using a JDBC URL and database credentials.
     * <p>
     * Connections are established directly through DriverManager.
     *
     * @param jdbcUrl the JDBC connection URL
     * @param user the database username
     * @param password the database password
     */
    public FingerprintImporter(String jdbcUrl, String user, String password) {
        this(() -> DriverManager.getConnection(jdbcUrl, user, password), DEFAULT_BATCH_SIZE);
    }

    /**
     * Creates an importer with a custom connection supplier and batch size.
     * <p>
     * This constructor provides control over how database connections
     * are obtained and how many records are inserted per batch.
     *
     * @param connectionSupplier the function used to obtain database connections
     * @param batchSize the maximum number of records inserted per batch
     * @throws NullPointerException if connectionSupplier is null
     * @throws IllegalArgumentException if batchSize is not a positive integer
     */
    public FingerprintImporter(ConnectionSupplier connectionSupplier, int batchSize) {
        this.connectionSupplier = Objects.requireNonNull(connectionSupplier);
        if (batchSize <= 0) {
            throw new IllegalArgumentException("batchSize must be > 0");
        }
        this.batchSize = batchSize;
    }

    /**
     * Creates a metadata extraction function using a regular expression
     * with named capture groups.
     * <p>
     * The regular expression must contain the following named groups:
     * <ul>
     *     <li>{@code subject}: identifies the subject.</li>
     *     <li>{@code impression}: identifies the impression number.</li>
     *     <li>{@code finger}: optionally identifies the finger.</li>
     * </ul>
     * <p>
     * If the {@code finger} group is omitted, its value defaults to {@code "0"}.
     * <p>
     * The expression is compiled without case sensitivity and must
     * match the entire normalized relative file path.
     *
     * @param regex the regular expression containing the named capture groups
     * @return a function that extracts fingerprint metadata from relative paths
     * @throws PatternSyntaxException if the regular expression contains invalid syntax
     */
    public Function<Path, FingerprintMetadata> createRegexParser(String regex) {
        Pattern pattern = Pattern.compile(regex, Pattern.CASE_INSENSITIVE);
        boolean hasFingerGroup = regex.contains("(?<finger>");

        return relativePath -> {
            String normalized = relativePath.toString().replace('\\', '/');
            Matcher matcher = pattern.matcher(normalized);
            if (!matcher.matches()) {
                throw new IllegalArgumentException("Path did not match pattern: " + normalized);
            }

            String subjectId = matcher.group("subject");
            String fingerId = hasFingerGroup ? matcher.group("finger") : "0";
            int impression = Integer.parseInt(matcher.group("impression"));

            return new FingerprintMetadata(subjectId, fingerId, impression);
        };
    }

    /**
     * Imports all eligible fingerprint images from the specified dataset.
     * <p>
     * The import process consists of the following steps:
     * <ol>
     *     <li>Collects image files matching the configured extensions.</li>
     *     <li>Extracts fingerprint metadata from each relative file path.</li>
     *     <li>Converts images into SourceAFIS fingerprint templates.</li>
     *     <li>Inserts the serialized templates into PostgreSQL in batches.</li>
     * </ol>
     * <p>
     * Image extraction is performed in parallel, while database
     * insertion uses the configured batch size.
     *
     * @param config the configuration describing the dataset to import
     * @throws Exception if file collection, template extraction, or
     *                   database insertion fails
     */
    public void importDataset(DatasetConfig config) throws Exception {
        long start = System.currentTimeMillis();

        List<Path> files = collectFiles(config);
        System.out.printf("[%s] Found %d images. Extracting templates at %.0f DPI...%n",
                config.datasetName(), files.size(), config.dpi());

        List<FingerprintRecord> records;

        try (ProgressBar pb = ProgressBar.builder()
                .setTaskName("Extracting templates")
                .setInitialMax(files.size())
                .setMaxRenderedLength(128)
                .setConsumer(new ConsoleProgressBarConsumer(System.out))
                .setStyle(ProgressBarStyle.UNICODE_BLOCK)
                .build()) {
            records = files.parallelStream()
                    .map(path -> {
                        FingerprintRecord record = extractRecord(config, path);
                        synchronized (pb) {
                            pb.step();
                        }
                        return record;
                    })
                    .toList();
        }

        insertBatch(records);

        System.out.printf("[%s] Imported %d records in %.2f s.%n",
                config.datasetName(), records.size(), (System.currentTimeMillis() - start) / 1000.0);
    }

    /**
     * Recursively collects regular files from the configured dataset
     * directory that have an allowed file extension.
     *
     * @param config the dataset configuration containing the root directory
     *               and permitted file extensions
     * @return a list of matching file paths
     * @throws Exception if an I/O error occurs while traversing the directory
     */
    private List<Path> collectFiles(DatasetConfig config) throws Exception {
        try (Stream<Path> walk = Files.walk(config.rootDir())) {
            return walk
                    .filter(Files::isRegularFile)
                    .filter(p -> hasAllowedExtension(p, config.allowedExtensions()))
                    .toList();
        }
    }

    /**
     * Reads a fingerprint image, extracts its metadata, and generates
     * a serialized SourceAFIS fingerprint template.
     *
     * @param config the dataset configuration containing image resolution
     *               and metadata extraction settings
     * @param fullPath the path to the fingerprint image
     * @return a fingerprint record containing the serialized template
     *         and its associated metadata
     * @throws RuntimeException if the image cannot be read, metadata
     *                          extraction fails, or template generation fails
     */
    private FingerprintRecord extractRecord(DatasetConfig config, Path fullPath) {
        Path relativePath = config.rootDir().relativize(fullPath);
        FingerprintMetadata meta = config.metadataExtractor().apply(relativePath);

        try {
            byte[] imageBytes = Files.readAllBytes(fullPath);
            FingerprintImage image = new FingerprintImage(
                    imageBytes,
                    new FingerprintImageOptions().dpi(config.dpi())
            );
            byte[] templateBytes = new FingerprintTemplate(image).toByteArray();
            return new FingerprintRecord(config.datasetName(), meta, templateBytes);
        } catch (Exception e) {
            throw new RuntimeException("Failed processing file: " + fullPath, e);
        }
    }

    /**
     * Inserts fingerprint records into PostgreSQL using JDBC batch operations.
     *
     * @param records the fingerprint records to insert
     * @throws SQLException if a database operation fails
     */
    private void insertBatch(List<FingerprintRecord> records) throws SQLException {
        try (Connection conn = connectionSupplier.get();
             ProgressBar pb = ProgressBar.builder()
                     .setTaskName("Inserting into PostgreSQL")
                     .setInitialMax(records.size())
                     .setMaxRenderedLength(128)
                     .setConsumer(new ConsoleProgressBarConsumer(System.out))
                     .setStyle(ProgressBarStyle.UNICODE_BLOCK)
                     .build()) {
            conn.setAutoCommit(false);

            try (PreparedStatement ps = conn.prepareStatement(INSERT_SQL)) {
                int pending = 0;

                for (FingerprintRecord rec : records) {
                    ps.setString(1, rec.dataset());
                    ps.setString(2, rec.meta().subjectId());
                    ps.setString(3, rec.meta().fingerId());
                    ps.setInt(4, rec.meta().impression());
                    ps.setBytes(5, rec.templateBytes());
                    ps.addBatch();

                    if (++pending == batchSize) {
                        ps.executeBatch();
                        pb.stepBy(pending);
                        pending = 0;
                    }
                }
                if (pending > 0) {
                    ps.executeBatch();
                    pb.stepBy(pending);
                }
                conn.commit();
            } catch (SQLException e) {
                conn.rollback();
                throw e;
            }
        }
    }

    /**
     * Determines whether a file has one of the permitted extensions.
     * <p>
     * The file extension is compared in lowercase, without requiring
     * the extension values to include a leading period.
     *
     * @param path the file path to examine
     * @param extensions the set of permitted file extensions
     * @return true if the file has an allowed extension; false otherwise
     */
    private boolean hasAllowedExtension(Path path, Set<String> extensions) {
        String name = path.getFileName().toString().toLowerCase();
        int dot = name.lastIndexOf('.');
        return dot != -1 && extensions.contains(name.substring(dot + 1));
    }

    /**
     * Configures the database connection, constructs the dataset
     * configuration from command-line arguments, and imports the
     * specified fingerprint dataset.
     *
     * <p>Supported command-line options include:
     * <ul>
     *     <li>{@code --dataset}: dataset name.</li>
     *     <li>{@code --path}: root directory containing fingerprint images.</li>
     *     <li>{@code --dpi}: source image resolution.</li>
     *     <li>{@code --extensions}: comma-separated list of allowed extensions.</li>
     *     <li>{@code --pattern}: regular expression used to extract metadata.</li>
     * </ul>
     *
     * @param args command-line arguments specifying dataset import settings
     * @throws Exception if configuration, template extraction, or database
     *                   insertion fails
     */
    static void main(String[] args) throws Exception {
        DatabaseConfig db = DatabaseConfig.fromEnvironment();

        var importer = new FingerprintImporter(
                db.jdbcUrlWithBatchRewrite(),
                db.user(),
                db.password()
        );

        // Parse command-line arguments
        Map<String, String> options = importer.parseArgs(args);

        // CASIA-FingerprintV5: captures "000" as subject, "L0"/"R3" as fingerId, and "0" as impression
        var casiaConfig = new FingerprintImporter.DatasetConfig(
                options.getOrDefault("dataset", "CASIA-FingerprintV5"),
                Path.of(options.getOrDefault("path", "data/CASIA-FingerprintV5(BMP)")).toAbsolutePath().normalize(),
                Double.parseDouble(options.getOrDefault("dpi", "512")),
                Arrays.stream(options.getOrDefault("extensions", "bmp").split(","))
                        .map(String::trim)
                        .map(String::toLowerCase)
                        .filter(s -> !s.isEmpty())
                        .collect(Collectors.toUnmodifiableSet()),
                importer.createRegexParser(options.getOrDefault("pattern",
                        ".*/(?<subject>\\d{3})_(?<finger>[LR]\\d)_(?<impression>\\d+)\\.bmp$"
                ))
        );

        importer.importDataset(casiaConfig);
    }

    /**
     * Parses command-line arguments into key-value option pairs.
     * <p>
     * Options must use the format {@code --key value}. Every option
     * must be followed by a value that does not begin with {@code --}.
     *
     * @param args the command-line arguments to parse
     * @return a map containing the parsed option names and their values
     * @throws IllegalArgumentException if an option is missing its value
     */
    private Map<String, String> parseArgs(String[] args) {
        Map<String, String> options = new HashMap<>();

        for (int i = 0; i < args.length; i++) {
            if (args[i].startsWith("--")) {
                String key = args[i].substring(2);

                if (i + 1 >= args.length || args[i + 1].startsWith("--")) {
                    throw new IllegalArgumentException("Missing value for --" + key);
                }

                options.put(key, args[++i]);
            }
        }

        return options;
    }
}
