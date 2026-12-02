
package edu.sjsu.cs228.fingerprint;

import java.awt.image.BufferedImage;
import java.awt.image.WritableRaster;

public final class ImageUtils {

    private ImageUtils() {
    }

    public static int[] toGray(BufferedImage img) {
        int w = img.getWidth();
        int h = img.getHeight();
        int[] gray = new int[w * h];

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int argb = img.getRGB(x, y);

                int alpha = (argb >>> 24) & 0xFF;
                int red = (argb >>> 16) & 0xFF;
                int green = (argb >>> 8) & 0xFF;
                int blue = argb & 0xFF;

                // Composite onto white background
                red = (red * alpha + 255 * (255 - alpha)) / 255;
                green = (green * alpha + 255 * (255 - alpha)) / 255;
                blue = (blue * alpha + 255 * (255 - alpha)) / 255;

                gray[y * w + x] = (int) Math.round(
                        0.299 * red +
                                0.587 * green +
                                0.114 * blue
                );
            }
        }

        return gray;
    }

    public static BufferedImage toImage(int[] g, int w, int h) {
        BufferedImage out = new BufferedImage(
                w, h, BufferedImage.TYPE_BYTE_GRAY
        );

        WritableRaster r = out.getRaster();

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                r.setSample(x, y, 0, g[y * w + x]);
            }
        }

        return out;
    }

    public static String label(double v) {
        return v == Math.floor(v)
                ? String.valueOf((int) v)
                : String.valueOf(v);
    }
}
