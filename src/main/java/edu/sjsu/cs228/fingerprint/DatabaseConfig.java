
package edu.sjsu.cs228.fingerprint;

import io.github.cdimascio.dotenv.Dotenv;

public record DatabaseConfig(
        String host,
        int port,
        String name,
        String user,
        String password
) {
    private static final Dotenv DOTENV = Dotenv.configure()
            .ignoreIfMissing()
            .load();

    public static DatabaseConfig fromEnvironment() {
        String password = env("DB_PASSWORD", null);

        if (password == null || password.isBlank()) {
            throw new IllegalStateException(
                    "DB_PASSWORD is not configured"
            );
        }

        return new DatabaseConfig(
                env("DB_HOST", "localhost"),
                Integer.parseInt(env("DB_PORT", "5432")),
                env("DB_NAME", "fingerprints"),
                env("DB_USER", "postgres"),
                password
        );
    }

    public String jdbcUrl() {
        return "jdbc:postgresql://" + host + ":" + port + "/" + name;
    }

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
