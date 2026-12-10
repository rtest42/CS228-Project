package edu.sjsu.cs228.fingerprint;

import io.github.cdimascio.dotenv.Dotenv;

/**
 * Stores the configuration settings required to connect to the fingerprint database.
 * <p>
 * Configuration values are obtained from environment variables or a {@code .env} file.
 *
 * @param host the database server hostname
 * @param port the database server port
 * @param name the database name
 * @param user the database username
 * @param password the database password
 */
public record DatabaseConfig(String host, int port, String name, String user, String password) {
    private static final Dotenv DOTENV = Dotenv.configure().ignoreIfMissing().load();

    /**
     * Creates a database configuration.
     * <p>
     * The database password must be configured. Other settings use default values if not provided.
     *
     * @return a {@code DatabaseConfig} containing the database connection settings
     * @throws IllegalStateException if {@code DB_PASSWORD} is not configured
     * @throws NumberFormatException if {@code DB_PORT} is not a valid integer
     */
    public static DatabaseConfig fromEnvironment() {
        String password = env("DB_PASSWORD", null);

        if (password == null || password.isBlank()) {
            throw new IllegalStateException("DB_PASSWORD is not configured");
        }

        return new DatabaseConfig(
                env("DB_HOST", "localhost"),
                Integer.parseInt(env("DB_PORT", "5432")),
                env("DB_NAME", "fingerprints"),
                env("DB_USER", "postgres"),
                password
        );
    }

    /**
     * Builds the JDBC connection URL for the configured PostgreSQL database.
     *
     * @return the PostgreSQL JDBC URL
     */
    public String jdbcUrl() {
        return "jdbc:postgresql://" + host + ":" + port + "/" + name;
    }

    /**
     * Builds the JDBC connection URL with batch insert rewriting enabled.
     * <p>
     * This option allows the PostgreSQL JDBC driver to optimize batched
     * insert operations.
     *
     * @return the PostgreSQL JDBC URL with batch insert rewriting enabled
     */
    public String jdbcUrlWithBatchRewrite() {
        return jdbcUrl() + "?reWriteBatchedInserts=true";
    }

    private static String env(String key, String fallback) {
        String value = System.getenv(key);

        if (value != null && !value.isBlank()) {
            return value;
        }

        return DOTENV.get(key, fallback);
    }
}
