import test from "node:test";
import assert from "node:assert/strict";

const ES_URL = process.env.ES_HOST || "http://127.0.0.1:9200";
const API_URL = process.env.API_URL || "http://127.0.0.1:8000";

test("1. Elasticsearch 8 cluster health & synced indices (aic_keyframes + aic_asr)", async () => {
  const healthRes = await fetch(`${ES_URL}/_cluster/health`);
  assert.equal(healthRes.status, 200, "Elasticsearch HTTP 9200 must return 200");
  const health = await healthRes.json();
  assert.ok(["green", "yellow"].includes(health.status), `Unexpected cluster status: ${health.status}`);

  const kfCountRes = await fetch(`${ES_URL}/aic_keyframes/_count`);
  assert.equal(kfCountRes.status, 200, "aic_keyframes index must exist");
  const kfCount = await kfCountRes.json();
  assert.ok(kfCount.count >= 177321, `Expected >= 177,321 keyframes in ES, got ${kfCount.count}`);

  const asrCountRes = await fetch(`${ES_URL}/aic_asr/_count`);
  assert.equal(asrCountRes.status, 200, "aic_asr index must exist");
  const asrCount = await asrCountRes.json();
  assert.ok(asrCount.count >= 110846, `Expected >= 110,846 ASR segments in ES, got ${asrCount.count}`);
});

test("2. Direct Elasticsearch BM25 Vietnamese folded search on aic_asr", async () => {
  const res = await fetch(`${ES_URL}/aic_asr/_search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      size: 5,
      query: {
        multi_match: {
          query: "Tép ruộng xào khế",
          fields: ["text^2", "text_fold"],
        },
      },
    }),
  });
  assert.equal(res.status, 200);
  const data = await res.json();
  const hits = data.hits?.hits || [];
  assert.ok(hits.length > 0, "Direct ES BM25 query must return ASR hits");
  assert.ok(
    hits.some((h) => h._source?.video_name === "L26_V110"),
    `Expected L26_V110 in top ES BM25 hits, got: ${hits.map((h) => h._source?.video_name).join(",")}`
  );
});

test("3. Backend /api/admin/reload-index & /api/status attach to Elasticsearch", async () => {
  const reloadRes = await fetch(`${API_URL}/api/admin/reload-index`, { method: "POST" });
  assert.equal(reloadRes.status, 200);

  const statusRes = await fetch(`${API_URL}/api/status`);
  assert.equal(statusRes.status, 200);
  const status = await statusRes.json();
  assert.equal(status.status, "ok");
  assert.equal(status.doc_backend, "elasticsearch", "Backend must actively use Elasticsearch doc_backend");
  assert.equal(status.pe_core_loaded, true, "PE-Core (1024-d) index must be loaded");
  assert.equal(status.pe_core_dim, 1024);
  assert.equal(status.siglip2_loaded, true, "SigLIP2 (768-d) index must be loaded");
  assert.equal(status.siglip2_dim, 768);
  assert.equal(status.faiss_enabled, true);
  assert.ok(status.keyframes >= 177321);
  assert.ok(status.asr_segments >= 110846);
});

test("4. Dark Console UI HTML & CSS served without hardcoded credentials", async () => {
  const htmlRes = await fetch(`${API_URL}/`);
  assert.equal(htmlRes.status, 200);
  const html = await htmlRes.text();
  assert.ok(html.includes("KEYFRAME INSPECTOR"), "Redesigned Dark Console UI must include KEYFRAME INSPECTOR");
  assert.ok(html.includes("MinMax (E4 70/30)"), "UI must expose E4 70/30 fusion selector");
  assert.ok(
    !/id="dresPassword"[^>]*\bvalue\s*=/i.test(html),
    "dresPassword input must not contain any hardcoded password value"
  );

  const cssRes = await fetch(`${API_URL}/style.css`);
  assert.equal(cssRes.status, 200);
  const css = await cssRes.text();
  assert.ok(css.includes("--canvas"), "Dark Console CSS tokens must be present");
});

test("5. Live Hybrid ASR Search (Elasticsearch BM25 + Vector RRF) & prefix filter", async () => {
  const url = new URL(`${API_URL}/api/search-asr`);
  url.searchParams.set("prompt", "Tép ruộng xào khế");
  url.searchParams.set("top_k", "10");
  const res = await fetch(url);
  assert.equal(res.status, 200);
  const data = await res.json();
  assert.ok(Array.isArray(data.results) && data.results.length > 0, "ASR search must return results");
  assert.equal(data.results[0].video_name, "L26_V110", `Expected top hit L26_V110, got ${data.results[0].video_name}`);
});

test("6. FAISS Find Similar, Rocchio D+/D- Feedback, Sequential Frames & Thumbnail API", async () => {
  const simRes = await fetch(`${API_URL}/api/search/similar?image_path=L21_V001/110.webp&top_k=10`);
  assert.equal(simRes.status, 200);
  const simData = await simRes.json();
  assert.ok(simData.results.length === 10);
  assert.notEqual(simData.results[0].image_path, "L21_V001/110.webp", "Similar search excludes exact query path");
  assert.equal(simData.results[0].video_name, "L21_V001");

  const rocRes = await fetch(`${API_URL}/api/search/rocchio`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt: "",
      positive_paths: ["L21_V001/100.webp", "L21_V001/101.webp"],
      negative_paths: ["L22_V001/010.webp"],
      top_k: 10,
    }),
  });
  assert.equal(rocRes.status, 200);
  const rocData = await rocRes.json();
  assert.ok(Array.isArray(rocData.results) && rocData.results.length === 10);

  const seqRes = await fetch(`${API_URL}/api/search/sequential-frames?video_name=L21_V001&center_frame_id=500`);
  assert.equal(seqRes.status, 200);
  const seqData = await seqRes.json();
  assert.ok(Array.isArray(seqData.results) && seqData.results.length > 0);

  const imgRes = await fetch(`${API_URL}/api/image?path=L21_V001/001.webp&w=240`);
  assert.equal(imgRes.status, 200);
  assert.equal(imgRes.headers.get("content-type"), "image/jpeg");
});

test("7. Visual NMS deduplication collapses 78 repeated L25 SIU TVC frames into 1 card", async () => {
  const res = await fetch(`${API_URL}/api/search/rocchio`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt: "",
      positive_paths: ["L25_V006/280.webp"],
      negative_paths: [],
      top_k: 50,
      dedup: 0.965,
    }),
  });
  assert.equal(res.status, 200);
  const data = await res.json();
  assert.ok(data.results.length === 50, `Expected 50 diverse results, got ${data.results.length}`);
  assert.equal(data.results[0].image_path, "L25_V006/280.webp");
  assert.ok(
    (data.results[0].dup_count || 0) >= 50,
    `Expected L25_V006/280.webp TVC to collapse >=50 duplicates, got dup_count=${data.results[0].dup_count}`
  );
  assert.notEqual(data.results[1].image_path, "L25_V026/057.webp", "Duplicate TVC copy must be suppressed");
});

