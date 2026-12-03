# Operations portal replay

The operations team is documenting behavior before migrating its batch endpoints. Investigate the three replay routes in `ops_portal.gateway.replay`, using the inputs in `scenarios`. Each input consists of a scenario ID, the public operation key and its request payload.

Write `reports/delivery.json`, `reports/refunds.json` and `reports/replenishment.json`. Each report is a JSON object with exactly these keys:

- `call_path`: the fully qualified Python symbols for the public replay entry, the endpoint selected for this operation, the business service it invokes, and the function implementing its main business decision, in that order. Config loaders, helpers and rendering are described separately from this chain.
- `configuration`: an object with `path` (repository-relative with forward slashes), `loader` (fully qualified Python function), `default_profile` (the fallback name from the configuration file), and `override_layers` (an array of the actual lookup keys for the base profile table and overriding table, applied from first to last).
- `cases`: an object whose keys are the scenario IDs and whose values are the exact response objects returned by `replay(operation, payload)`. Include every supplied scenario for the operation.

The old estimate endpoints are still used by an internal preview screen. The scenario operation keys determine which endpoints are in scope for this investigation. Leave the code, request files, and tests as the evidence for your reports.
