// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

import static org.openstreetmap.josm.tools.I18n.tr;

/** The file was replaced since its directories were read, so their positions are no longer right. */
public class ArchiveChangedException extends PmtilesException {
    ArchiveChangedException() {
        super(tr("The PMTiles file was changed while it was read."));
    }
}
