// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery;

import javax.imageio.ImageIO;
import javax.imageio.spi.IIORegistry;

import org.openstreetmap.josm.actions.ExtensionFileFilter;
import org.openstreetmap.josm.gui.MainApplication;
import org.openstreetmap.josm.gui.MainMenu;
import org.openstreetmap.josm.io.session.SessionReader;
import org.openstreetmap.josm.io.session.SessionWriter;
import org.openstreetmap.josm.plugins.Plugin;
import org.openstreetmap.josm.plugins.PluginInformation;
import org.openstreetmap.josm.plugins.pmtilesimagery.layer.PmtilesLayer;
import org.openstreetmap.josm.plugins.pmtilesimagery.session.PmtilesSessionExporter;
import org.openstreetmap.josm.plugins.pmtilesimagery.session.PmtilesSessionImporter;

import com.twelvemonkeys.imageio.plugins.webp.WebPImageReaderSpi;

/** Shows raster PMTiles archives as imagery layers. */
public class PmtilesImageryPlugin extends Plugin {
    /** @param info from JOSM */
    public PmtilesImageryPlugin(PluginInformation info) {
        super(info);
        registerWebpReader();
        MainMenu.add(MainApplication.getMenu().imagerySubMenu, new OpenPmtilesAction());
        ExtensionFileFilter.addImporter(new PmtilesFileImporter());
        ExtensionFileFilter.updateAllFormatsImporter();
        SessionWriter.registerSessionLayerExporter(PmtilesLayer.class, PmtilesSessionExporter.class);
        SessionReader.registerSessionLayerImporter(PmtilesSessionExporter.TYPE, PmtilesSessionImporter.class);
    }

    /** Java cannot read WebP. Does nothing when a reader is there, for example from the plugin ImageIO. */
    static void registerWebpReader() {
        if (!ImageIO.getImageReadersByFormatName("webp").hasNext()) {
            IIORegistry.getDefaultInstance().registerServiceProvider(new WebPImageReaderSpi());
        }
    }
}
