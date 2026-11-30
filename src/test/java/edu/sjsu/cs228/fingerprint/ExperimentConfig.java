package edu.sjsu.cs228.fingerprint;

import java.io.IOException;
import java.io.InputStream;
import java.util.Arrays;
import java.util.Properties;

public final class ExperimentConfig {

    private static final Properties PROPERTIES = loadProperties();

    private ExperimentConfig() {}

    private static Properties loadProperties() {
        Properties properties = new Properties();

        try (InputStream input = ExperimentConfig.class
                .getClassLoader()
                .getResourceAsStream("src/test/resources/experiment.properties")) {

            if (input == null) {
                throw new IllegalStateException(
                        "experiment.properties not found in test resources"
                );
            }

            properties.load(input);
            return properties;

        } catch (IOException e) {
            throw new IllegalStateException(
                    "Failed to load experiment.properties", e
            );
        }
    }

    public static double[] getDoubles(String key) {
        String value = PROPERTIES.getProperty(key);

        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(
                    "Missing experiment property: " + key
            );
        }

        return Arrays.stream(value.split(","))
                .map(String::trim)
                .mapToDouble(Double::parseDouble)
                .toArray();
    }

    public static long getLong(String key) {
        return Long.parseLong(
                PROPERTIES.getProperty(key)
        );
    }
}
