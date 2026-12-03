# Inventory movement imports

The stock ledger consumes movement batches from three independent vendor systems. The existing public entry point is `inventory.importer.load_movements(source, payload)`.
The dispatcher and shared contracts already exist. Implement each vendor's batch reader and per-record normalizer in its own package.

## Shared behavior

- Return a tuple of `Movement(reference, sku, warehouse, delta, at)`+ objects in source order. Empty input or a well-formed empty vendor batch returns an empty tuple.
- Trim references, SKUs and warehouses. References are case-sensitive and must be nonempty. SKUs and warehouses are uppercased and then must match `[A-Z0-9-]+`+.
- A reference may appear only once per input batch. A repeated trimmed reference is an error at the repeated record. Every invalid batch raises `ImportIssue`+ rather than returning usable rows from a partial import.
- Quantities are nonzero signed integers. Vendors supply positive units and a direction. Convert all timestamps to aware UTC `datetime`+s.
- Report bad input as `ImportIssue(source, record, detail)`+. `source`+ and `record`+ are public attributes. The exception message should explain the problem, with no required wording. `inventory.contracts`+ contains helpers for shared field validation and reference tracking.

## Spreadsheet vendor

`source='sheets'`+ uses a CSV header and quoted fields. It accepts an optional initial UTF-8 BOM. Columns may be reordered and extra columns are ignored.

| Header | Meaning |
| --- | --- |
| event_id | Movement reference |
| sku | Product code |
| warehouse | Warehouse code |
| operation | `received`+ adds units and `shipped`+ subtracts units |
| units | A positive string of ASCII decimal digits after trimming |
| occurred_utc | UTC wall time in `YYYY-MM-DD HH:MM:SS`+ form |

The reader rejects missing or repeated headers and rows with a different number of columns from the header. It treats physically blank lines as separators, reads quoted fields with the normal CSV rules and rejects malformed CSV. A missing or invalid header and CSV syntax errors report position 0. Data-row errors use a 1-based index among nonblank records after the header. A header without rows is a valid empty batch.

## Scanner vendor

`source='scanners'`+ uses one JSON object per nonblank physical line. Blank and whitespace-only lines are skipped. Errors use physical line numbers starting at 1.

| JSON path | Meaning |
| --- | --- |
| id | Movement reference |
| item.sku | Product code |
| site.code | Warehouse code |
| change.kind | `put`+ adds units and `pick`+ subtracts units |
| change.count | A positive JSON integer |
| at | ISO 8601 timestamp with `Z`+ or an explicit signed UTC offset |

Required nested fields must be JSON objects at their parent level. Treat strings, floats and booleans as invalid counts. Convert nonzero time offsets to UTC. Ignore extra object keys.

## Carrier vendor

`source='carriers'`+ uses XML whose root is `transfers`+ in namespace `urn:stock:transfers:v1`+. The document may use the default namespace or an explicit prefix.

Each direct child is a `movement`+ in that namespace. Read the `id`+ and `direction`+ attributes from each movement. Direction `inbound`+ adds units, and `outbound`+ subtracts them. Read one direct child for each of `sku`+, `warehouse`+, `units`+ and `at`+ in the vendor namespace. Ignore other movement fields. Units must be positive ASCII decimal digits after trimming, and the time format is `YYYYMMDDTHHMMSSZ`+.

An invalid XML document or an unexpected root reports position 0. An unexpected direct child of the root, missing or duplicated required movement fields, bad data and repeated IDs report the 1-based position within the root's direct children.

The vendor files in `samples`+ are used by the smoke tests. Run them from this repository's root with `python -m pytest -q`+.
