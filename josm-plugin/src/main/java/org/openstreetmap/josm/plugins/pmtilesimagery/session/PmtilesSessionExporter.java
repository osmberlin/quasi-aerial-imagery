// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.session;

import java.io.IOException;

import org.openstreetmap.josm.io.session.ImagerySessionExporter;
import org.openstreetmap.josm.io.session.SessionWriter.ExportSupport;
import org.openstreetmap.josm.plugins.pmtilesimagery.layer.PmtilesLayer;
import org.w3c.dom.Element;

/** Saves the layer in a session: as JOSM saves imagery (address, offset, opacity, filters), under a type of its own. */
public class PmtilesSessionExporter extends ImagerySessionExporter {
    /** The type of the layer in the session file */
    public static final String TYPE = "pmtiles-imagery";

    /** @param layer the layer to save */
    public PmtilesSessionExporter(PmtilesLayer layer) {
        super(layer);
    }

    @Override
    public Element export(ExportSupport support) throws IOException {
        final Element element = super.export(support);
        element.setAttribute("type", TYPE);
        return element;
    }
}
