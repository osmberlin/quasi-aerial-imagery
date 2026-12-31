// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery;

/** Opens the registration of the WebP reader to the tests in the other packages. */
public final class WebpForTests {
    private WebpForTests() {
    }

    public static void register() {
        PmtilesImageryPlugin.registerWebpReader();
    }
}
