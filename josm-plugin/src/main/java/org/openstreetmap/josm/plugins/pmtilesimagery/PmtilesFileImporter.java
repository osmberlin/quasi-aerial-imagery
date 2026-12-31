// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery;

import static org.openstreetmap.josm.tools.I18n.tr;

import java.io.File;
import java.io.IOException;

import org.openstreetmap.josm.actions.ExtensionFileFilter;
import org.openstreetmap.josm.gui.io.importexport.FileImporter;
import org.openstreetmap.josm.gui.progress.ProgressMonitor;
import org.openstreetmap.josm.gui.util.GuiHelper;
import org.openstreetmap.josm.gui.MainApplication;
import org.openstreetmap.josm.plugins.pmtilesimagery.layer.ArchiveInfo;
import org.openstreetmap.josm.plugins.pmtilesimagery.layer.PmtilesLayer;

/** Opens archives from "File > Open", by drag and drop, and from the command line. */
class PmtilesFileImporter extends FileImporter {
    static final ExtensionFileFilter FILTER =
            new ExtensionFileFilter("pmtiles", "pmtiles", tr("PMTiles imagery") + " (*.pmtiles)");

    PmtilesFileImporter() {
        super(FILTER);
    }

    @Override
    public void importData(File file, ProgressMonitor progressMonitor) throws IOException {
        final ArchiveInfo info = ArchiveInfo.open(file.toURI());
        GuiHelper.runInEDT(() -> MainApplication.getLayerManager().addLayer(new PmtilesLayer(info)));
    }
}
