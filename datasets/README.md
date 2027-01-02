# GovAssist datasets

Folders map to citizenship, passport, national_id, driving_license, civil_registration.
Each folder can contain PDFs and a manifest.json array. Required fields per PDF:

```json
[{"file":"notice.pdf","title":"Official notice","source_url":"https://example.gov.np/notice","department":"Issuing department","language":"ne"}]
```

Optional `categories` adds other known category slugs. Use actual official source URLs; the example is a placeholder. Do not place personal documents here. Files are not ingested automatically.

From gov-assist-backend:

```
npm run datasets:import -- --root ../gov-assist-ai/datasets
npm run datasets:import -- --root ../gov-assist-ai/datasets --apply
```

The first command previews only. Both request admin credentials; password input is hidden. Set DATASET_API_URL for a separately hosted backend (HTTPS required except localhost). Imports use existing durable upload/indexing jobs. Repeat to resume; identical PDFs are not duplicated. Categories may also be assigned in the admin library without reindexing.
