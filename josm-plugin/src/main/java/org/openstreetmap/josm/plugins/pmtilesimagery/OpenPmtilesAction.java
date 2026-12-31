// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery;

import static org.openstreetmap.josm.tools.I18n.tr;

import java.awt.GridBagLayout;
import java.awt.event.ActionEvent;
import java.io.File;

import javax.swing.JButton;
import javax.swing.JLabel;
import javax.swing.JPanel;

import org.openstreetmap.josm.actions.JosmAction;
import org.openstreetmap.josm.gui.ExtendedDialog;
import org.openstreetmap.josm.gui.MainApplication;
import org.openstreetmap.josm.gui.widgets.AbstractFileChooser;
import org.openstreetmap.josm.gui.widgets.FileChooserManager;
import org.openstreetmap.josm.gui.widgets.HistoryComboBox;
import org.openstreetmap.josm.plugins.pmtilesimagery.archive.PmtilesException;
import org.openstreetmap.josm.plugins.pmtilesimagery.layer.ArchiveInfo;
import org.openstreetmap.josm.tools.GBC;

/** Asks for the address or the file of an archive. Remembers the last ones. */
class OpenPmtilesAction extends JosmAction {
    private static final String HISTORY = "pmtiles-imagery.history";
    private static final int COLUMNS = 45;

    OpenPmtilesAction() {
        super(tr("PMTiles imagery..."), "pmtiles-imagery", tr("Show the images of a PMTiles file as a layer"),
                null, true, "pmtiles-imagery/open", false);
    }

    @Override
    public void actionPerformed(ActionEvent event) {
        final HistoryComboBox input = new HistoryComboBox();
        input.getModel().prefs().load(HISTORY);
        // it would add the rest of an old address behind the new one
        input.setAutocompleteEnabled(false);
        input.getEditorComponent().setColumns(COLUMNS);
        final JButton choose = new JButton(tr("Choose file..."));
        choose.addActionListener(e -> {
            final File file = chooseFile();
            if (file != null) {
                input.setText(file.getPath());
            }
        });
        final JPanel panel = new JPanel(new GridBagLayout());
        panel.add(new JLabel(tr("Address (https://….pmtiles) or file:")), GBC.eol());
        panel.add(input, GBC.std().fill(GBC.HORIZONTAL).insets(0, 5, 5, 0));
        panel.add(choose, GBC.eol().insets(0, 5, 0, 0));

        final ExtendedDialog dialog = new ExtendedDialog(MainApplication.getMainFrame(), tr("PMTiles imagery"),
                tr("Add layer"), tr("Cancel"));
        dialog.setContent(panel, false);
        dialog.setButtonIcons("ok", "cancel");
        if (dialog.showDialog().getValue() != 1) {
            return;
        }
        try {
            MainApplication.worker.submit(new OpenPmtilesTask(ArchiveInfo.addressOf(input.getText())));
            input.addCurrentItemToHistory();
            input.getModel().prefs().save(HISTORY);
        } catch (PmtilesException e) {
            OpenPmtilesTask.showError(e.getMessage());
        }
    }

    private static File chooseFile() {
        final AbstractFileChooser chooser = new FileChooserManager(true)
                .createFileChooser(false, tr("Choose a PMTiles file"), PmtilesFileImporter.FILTER,
                        javax.swing.JFileChooser.FILES_ONLY)
                .openFileChooser();
        return chooser == null ? null : chooser.getSelectedFile();
    }
}
