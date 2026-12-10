package edu.sjsu.cs228.fingerprint;

import java.io.IOException;
import java.nio.file.*;
import java.util.List;
import java.util.stream.Stream;

/**
 * Provides utility methods for locating and collecting fingerprint image files.
 */
public final class FingerprintFiles {

    private FingerprintFiles() {
    }

    /**
     * Collects all BMP image files belonging to subjects with numeric
     * directory names less than the specified subject limit.
     * <p>
     * The source directory and its subdirectories are recursively searched.
     * Only regular files with a {@code .bmp} extension are included.
     * The resulting paths are sorted before being returned.
     *
     * @param src the root directory containing the fingerprint dataset
     * @param subjects the exclusive upper limit for numeric subject directory names
     * @return a sorted list of paths to matching BMP image files
     * @throws IOException if an I/O error occurs while accessing the directory
     */
    public static List<Path> collectBmpFiles(Path src, int subjects)
            throws IOException {

        try (Stream<Path> walk = Files.walk(src)) {
            return walk
                    .filter(Files::isRegularFile)
                    .filter(p -> p.toString().toLowerCase().endsWith(".bmp"))
                    .filter(p -> {
                        String top = src.relativize(p).getName(0).toString();

                        return top.chars().allMatch(Character::isDigit)
                                && Integer.parseInt(top) < subjects;
                    })
                    .sorted()
                    .toList();
        }
    }
}