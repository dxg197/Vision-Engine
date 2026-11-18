// On-device storage (IndexedDB). Product models, activity log and settings stay on the device. Photos are never stored.
// Version 2 adds "results": the hash-chained gg-inspection-result/1 records (keyed by seq). Upgrading keeps all data.
const DB = "ve-station", VERSION = 2;

function open() {
  return new Promise((res, rej) => {
    const r = indexedDB.open(DB, VERSION);
    r.onupgradeneeded = () => {
      const db = r.result;
      if (!db.objectStoreNames.contains("skus")) db.createObjectStore("skus");
      if (!db.objectStoreNames.contains("events")) db.createObjectStore("events", { autoIncrement: true });
      if (!db.objectStoreNames.contains("settings")) db.createObjectStore("settings");
      if (!db.objectStoreNames.contains("results")) db.createObjectStore("results", { keyPath: "seq" });
    };
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
}

let dbp = null;
const db = () => (dbp ||= open());

async function tx(store, mode, fn) {
  const d = await db();
  return new Promise((res, rej) => {
    const t = d.transaction(store, mode), s = t.objectStore(store);
    const out = fn(s);
    t.oncomplete = () => res(out && "result" in out ? out.result : out);
    t.onerror = () => rej(t.error);
  });
}

export const store = {
  putSku: (json) => tx("skus", "readwrite", s => s.put(json, json.sku)),
  getSku: (name) => tx("skus", "readonly", s => s.get(name)),
  allSkus: () => tx("skus", "readonly", s => s.getAll()),
  deleteSku: (name) => tx("skus", "readwrite", s => s.delete(name)),
  log: (e) => tx("events", "readwrite", s => s.add({ t: Date.now(), ...e })),
  recent: async (n = 200) => (await tx("events", "readonly", s => s.getAll())).slice(-n).reverse(),
  getSetting: (k, dflt) => tx("settings", "readonly", s => s.get(k)).then(v => (v === undefined ? dflt : v)),
  setSetting: (k, v) => tx("settings", "readwrite", s => s.put(v, k)),
  // result records: add() (not put) so an existing seq can never be overwritten
  addResult: (rec) => tx("results", "readwrite", s => s.add(rec)),
  lastResult: async () => { const all = await tx("results", "readonly", s => s.getAll()); return all.length ? all[all.length - 1] : null; },
  allResults: () => tx("results", "readonly", s => s.getAll()),
  clearAll: async () => { for (const s of ["skus", "events", "settings", "results"]) await tx(s, "readwrite", st => st.clear()); },
};
