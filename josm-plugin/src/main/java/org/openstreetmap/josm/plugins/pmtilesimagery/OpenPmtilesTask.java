// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery;

import static org.openstreetmap.josm.tools.I18n.tr;

import java.io.IOException;
import java.net.URI;

import javax.swing.JOptionPane;

import org.openstreetmap.josm.gui.MainApplication;
import org.openstreetmap.josm.gui.PleaseWaitRunnable;
import org.openstreetmap.josm.plugins.pmtilesimagery.layer.ArchiveInfo;
import org.openstreetmap.josm.plugins.pmtilesimagery.layer.PmtilesLayer;
import org.openstreetmap.josm.tools.Logging;
import org.openstreetmap.josm.tools.Utils;

/** Opens an archive in the background and adds its layer, or says why it cannot be shown. */
class OpenPmtilesTask extends PleaseWaitRunnable {
    private static final int MESSAGE_WIDTH = 400;

    private final URI address;
    private ArchiveInfo info;
    private IOException failure;
    private boolean canceled;

    OpenPmtilesTask(URI address) {
        super(tr("Open PMTiles imagery"));
        this.address = address;
    }

    @Override
    protected void realRun() {
        try {
            info = ArchiveInfo.open(address);
        } catch (IOException e) {
            Logging.warn(e);
            failure = e;
        }
    }

    /** A request cannot be stopped, but its result is dropped */
    @Override
    protected void cancel() {
        canceled = true;
    }

    @Override
    protected void finish() {
        if (canceled) {
            return;
        }
        if (info != null) {
            MainApplication.getLayerManager().addLayer(new PmtilesLayer(info));
        } else if (failure != null) {
            showError(messageOf(failure, address));
        }
    }

    static void showError(String message) {
        JOptionPane.showMessageDialog(MainApplication.getMainFrame(), "<html><body style='width: " + MESSAGE_WIDTH + "px'>"
                + Utils.escapeReservedCharactersHTML(message) + "</body></html>", tr("PMTiles imagery"), JOptionPane.ERROR_MESSAGE);
    }

    static String messageOf(IOException failure, URI address) {
        if (failure instanceof java.net.UnknownHostException) {
            return tr("The server {0} was not found.", address.getHost());
        }
        final String message = failure.getMessage();
        return tr("{0} cannot be opened: {1}", address, message == null ? failure.getClass().getSimpleName() : message);
    }
}
