package edu.sjsu.cs228.fingerprint;

import com.machinezoo.sourceafis.FingerprintImage;
import com.machinezoo.sourceafis.FingerprintImageOptions;
import com.machinezoo.sourceafis.FingerprintMatcher;
import com.machinezoo.sourceafis.FingerprintTemplate;

import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.*;
import java.util.Arrays;

/**
 * Temporary check: are the images on disk the same as the templates stored in the DB?
 * Run from the project root so that data/ resolves.
 */
public class TemplateCheck {

    static byte[] dbTemplate(DatabaseConfig db, String dataset, String subject, String finger, String impression)
            throws SQLException {
        String sql = "SELECT template FROM fingerprints WHERE dataset = ? AND subject_id = ? AND finger_id = ? AND impression = ?";
        try (Connection c = DriverManager.getConnection(db.jdbcUrl(), db.user(), db.password());
             PreparedStatement st = c.prepareStatement(sql)) {
            st.setString(1, dataset);
            st.setString(2, subject);
            st.setString(3, finger);
            st.setInt(4, Integer.parseInt(impression));
            try (ResultSet rs = st.executeQuery()) {
                if (!rs.next()) throw new IllegalStateException("Not in DB: " + dataset + " " + subject + "/" + finger + "/" + impression);
                return rs.getBytes(1);
            }
        }
    }

    static byte[] fromFile(String dataset, String subject, String finger, String impression) throws Exception {
        // finger is like "R0": hand folder is its first char
        Path p = Path.of("data", dataset, subject, finger.substring(0, 1),
                subject + "_" + finger + "_" + impression + ".bmp");
        System.out.println("Reading " + p.toAbsolutePath());
        FingerprintImage img = new FingerprintImage(Files.readAllBytes(p), new FingerprintImageOptions().dpi(512));
        return new FingerprintTemplate(img).toByteArray();
    }

    public static void main(String[] args) throws Exception {
        DatabaseConfig db = DatabaseConfig.fromEnvironment();
        String dataset = args.length > 0 ? args[0] : "CASIA-crop60";

        String[][] pair = {{"009", "R0", "2"}, {"095", "R0", "3"}};
        byte[][] file = new byte[2][], stored = new byte[2][];

        for (int i = 0; i < 2; i++) {
            String[] k = pair[i];
            file[i] = fromFile(dataset, k[0], k[1], k[2]);
            stored[i] = dbTemplate(db, dataset, k[0], k[1], k[2]);
            System.out.printf("%s/%s/%s  bytes equal: %b%n", k[0], k[1], k[2], Arrays.equals(file[i], stored[i]));
        }

        double fromFiles = new FingerprintMatcher(new FingerprintTemplate(file[0]))
                .match(new FingerprintTemplate(file[1]));
        double fromDb = new FingerprintMatcher(new FingerprintTemplate(stored[0]))
                .match(new FingerprintTemplate(stored[1]));
        System.out.printf("Score from files: %.2f%nScore from DB:    %.2f%n", fromFiles, fromDb);

        byte[] stored2 = dbTemplate(db, "CASIA-crop60", "009", "R0", "2");
        try (var dirs = Files.list(Path.of("data"))) {
            for (Path d : dirs.filter(x -> x.getFileName().toString().startsWith("CASIA-")).toList()) {
                Path p = d.resolve("009").resolve("R").resolve("009_R0_2.bmp");
                if (!Files.isRegularFile(p)) continue;
                byte[] t = new FingerprintTemplate(new FingerprintImage(
                        Files.readAllBytes(p), new FingerprintImageOptions().dpi(512))).toByteArray();
                System.out.println(d.getFileName() + " -> " + Arrays.equals(t, stored2));
            }
        }

        byte[] baseStored = dbTemplate(db, "CASIA-FingerprintV5", "009", "R0", "2");
        byte[] baseFile = new FingerprintTemplate(new FingerprintImage(
                Files.readAllBytes(Path.of("data", "CASIA-FingerprintV5(BMP)", "009", "R", "009_R0_2.bmp")),
                new FingerprintImageOptions().dpi(512))).toByteArray();
        System.out.println("baseline bytes equal: " + Arrays.equals(baseFile, baseStored));
        try (var dirs = Files.list(Path.of("data"))) {
            for (Path d : dirs.filter(x -> x.getFileName().toString().startsWith("CASIA-")).toList()) {
                Path pa = d.resolve("009").resolve("R").resolve("009_R0_2.bmp");
                Path pb = d.resolve("095").resolve("R").resolve("095_R0_3.bmp");
                if (!Files.isRegularFile(pa) || !Files.isRegularFile(pb)) continue;
                var opts = new FingerprintImageOptions().dpi(512);
                var ta = new FingerprintTemplate(new FingerprintImage(Files.readAllBytes(pa), opts));
                var tb = new FingerprintTemplate(new FingerprintImage(Files.readAllBytes(pb), opts));
                System.out.printf("%s -> %.2f%n", d.getFileName(), new FingerprintMatcher(ta).match(tb));
            }
        }
    }
}