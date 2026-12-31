// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.session;

import static org.openstreetmap.josm.tools.I18n.tr;

import java.io.IOException;
import java.util.HashMap;
import java.util.Map;

import org.openstreetmap.josm.data.imagery.OffsetBookmark;
import org.openstreetmap.josm.gui.layer.Layer;
import org.openstreetmap.josm.gui.progress.ProgressMonitor;
import org.openstreetmap.josm.io.IllegalDataException;
import org.openstreetmap.josm.io.session.SessionAwareReadApply;
import org.openstreetmap.josm.io.session.SessionLayerImporter;
import org.openstreetmap.josm.io.session.SessionReader.ImportSupport;
import org.openstreetmap.josm.plugins.pmtilesimagery.layer.ArchiveInfo;
import org.openstreetmap.josm.plugins.pmtilesimagery.layer.PmtilesLayer;
import org.openstreetmap.josm.tools.Logging;
import org.w3c.dom.Element;
import org.w3c.dom.Node;

/** Opens the layer of a saved session. */
public class PmtilesSessionImporter implements SessionLayerImporter {
    @Override
    public Layer load(Element element, ImportSupport support, ProgressMonitor progressMonitor)
            throws IOException, IllegalDataException {
        final Map<String, String> properties = properties(element);
        final String url = properties.get("url");
        if (url == null) {
            throw new IllegalDataException(tr("The PMTiles layer in the session has no address."));
        }
        final PmtilesLayer layer = new PmtilesLayer(ArchiveInfo.open(ArchiveInfo.addressOf(url)));
        layer.getDisplaySettings().applyFromPropertiesMap(properties);
        final String zoom = properties.get("zoom-level");
        if (zoom != null && !layer.getDisplaySettings().isAutoZoom()) {
            support.addPostLayersTask(() -> {
                try {
                    layer.setZoomLevel(Integer.parseInt(zoom));
                } catch (NumberFormatException e) {
                    Logging.warn(e);
                }
            });
        }
        final Element offset = child(element, "offset");
        if (offset != null) {
            layer.getDisplaySettings().setOffsetBookmark(OffsetBookmark.fromPropertiesMap(properties(offset)));
        }
        final Element filters = child(element, "filters");
        if (filters != null) {
            final Map<String, String> settings = properties(filters);
            layer.getFilterSettings().getProcessors().forEach(processor -> {
                if (processor instanceof SessionAwareReadApply filter) {
                    filter.applyFromPropertiesMap(settings);
                }
            });
        }
        return layer;
    }

    private static Element child(Element element, String name) {
        for (Node node = element.getFirstChild(); node != null; node = node.getNextSibling()) {
            if (node instanceof Element found && name.equals(found.getTagName())) {
                return found;
            }
        }
        return null;
    }

    private static Map<String, String> properties(Element element) {
        final Map<String, String> result = new HashMap<>();
        for (Node node = element.getFirstChild(); node != null; node = node.getNextSibling()) {
            if (node instanceof Element property && property.getElementsByTagName("*").getLength() == 0) {
                result.put(property.getTagName(), property.getTextContent());
            }
        }
        return result;
    }
}
