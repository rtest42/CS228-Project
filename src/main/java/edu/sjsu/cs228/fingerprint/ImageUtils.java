package edu.sjsu.cs228.fingerprint;

import java.awt.image.BufferedImage;
import java.awt.image.WritableRaster;

/**
 * Provides utility methods for converting between color and grayscale images
 * and formatting numeric labels.
 */
public final class ImageUtils {

    private ImageUtils() {
    }

    /**
     * Creates a {@link BufferedImage} into a 1-D grayscale pixel array.
     * <p>
     * Pixels are converted to grayscale using the standard weighted luminance formula.
     * <p>
     * Transparent pixels are composited onto a white background before
     * calculating the grayscale values.
     *
     * @param img the source image to convert
     * @return a one-dimensional array containing grayscale pixel values
     * @throws NullPointerException if {@code img} is {@code null}
     */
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

                gray[y * w + x] = (int) Math.round(0.299 * red + 0.587 * green + 0.114 * blue);
            }
        }

        return gray;
    }

    /**
     * Creates a grayscale {@link BufferedImage} from a 1-D array of grayscale pixel values.
     *
     * @param g the array containing grayscale pixel values
     * @param w the width of the resulting image
     * @param h the height of the resulting image
     * @return a grayscale {@code BufferedImage} containing the specified pixels
     * @throws IllegalArgumentException if the image dimensions are invalid
     * @throws NullPointerException if {@code g} is {@code null}
     */
    public static BufferedImage toImage(int[] g, int w, int h) {
        BufferedImage out = new BufferedImage(w, h, BufferedImage.TYPE_BYTE_GRAY);

        WritableRaster r = out.getRaster();

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                r.setSample(x, y, 0, g[y * w + x]);
            }
        }

        return out;
    }

    /**
     * Converts a double value into a string representation.
     * <p>
     * No decimal is included if the value is a whole number.
     *
     * @param v the numeric value to format
     * @return the formatted string representation of the value
     */
    public static String label(double v) {
        return v == Math.floor(v) ? String.valueOf((int) v) : String.valueOf(v);
    }
}
