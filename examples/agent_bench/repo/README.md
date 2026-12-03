# ParcelOps

ParcelOps is a small Python service for depot scan intake, picklist pagination, and outbound manifests. The repository uses standard Python data types and has no service or database dependency.

Run the smoke tests with `python -m pytest -q`.

- `parcelops.intake.receive_scan` handles public scan events and returns whether a record was queued. A pending record includes the source depot, scan ID, attempt ID, and status.
- `parcelops.picklist.list_page` accepts ready shipment records with distinct integer sequence numbers and returns a page and optional next cursor.
- `parcelops.manifest.build_manifest` lists ready IDs for a given depot.
- `parcelops.grace.is_in_grace` returns whether a scan was made between its scheduled time and the configured grace limit, inclusive at both ends.
