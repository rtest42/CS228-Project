package edu.sjsu.cs228.fingerprint;

import java.io.IOException;
import java.nio.file.*;
import java.util.List;
import java.util.stream.Stream;

public final class FingerprintFiles {

    private FingerprintFiles() {
    }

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