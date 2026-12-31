// License: GPL. For details, see LICENSE file.
package org.openstreetmap.josm.plugins.pmtilesimagery.archive;

/** The server answered with an error status. */
public class HttpStatusException extends PmtilesException {
    private final int status;

    /**
     * @param status the HTTP status
     * @param message what is wrong, translated
     */
    public HttpStatusException(int status, String message) {
        super(message);
        this.status = status;
    }

    /** @return the HTTP status */
    public int getStatus() {
        return status;
    }
}
