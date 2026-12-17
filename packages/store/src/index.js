import { mkdir, readFile, writeFile, rename, unlink, stat } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/**
 * A small JSON document store behind a repository interface.
 *
 * Each service owns its own collections, so two processes never write the same
 * file. Swapping this for Postgres or Mongo means implementing the same five
 * methods — nothing above this layer knows where records live.
 */

/**
 * Anchored to the repository root, not to the current working directory.
 *
 * Each service is launched from its own folder, so a relative `./data` would
 * give every service a private store and they would silently stop seeing each
 * other's records. `FLOW_DATA_DIR` overrides this for split deployments where
 * the packages are not siblings of the data directory. A relative override
 * anchors to the repository root as well, so it never depends on the caller's
 * working directory.
 */
const PACKAGE_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..');
const DATA_DIR = process.env.FLOW_DATA_DIR
  ? path.isAbsolute(process.env.FLOW_DATA_DIR)
    ? path.resolve(process.env.FLOW_DATA_DIR)
    : path.resolve(PACKAGE_ROOT, process.env.FLOW_DATA_DIR)
  : path.join(PACKAGE_ROOT, 'data');

/**
 * Serialises writes per file. Without this, two overlapping requests can each
 * read the same array and the second write silently discards the first.
 * @type {Map<string, Promise<unknown>>}
 */
const writeChains = new Map();

/**
 * @param {string} file
 * @param {() => Promise<unknown>} task
 */
function enqueue(file, task) {
  const previous = writeChains.get(file) ?? Promise.resolve();
  const next = previous.then(task, task);
  writeChains.set(
    file,
    next.catch(() => undefined),
  );
  return next;
}

/**
 * Writes through a temp file so a crash mid-write cannot truncate the store.
 * @param {string} file
 * @param {unknown} data
 * @param {number} [space] JSON indentation; 0 keeps large collections compact.
 */
async function atomicWrite(file, data, space = 2) {
  await mkdir(path.dirname(file), { recursive: true });
  const temp = `${file}.${process.pid}.tmp`;
  const serialized = JSON.stringify(data, null, space);
  await writeFile(temp, serialized, 'utf-8');

  try {
    await rename(temp, file);
  } catch (error) {
    // Windows can refuse a rename onto an open handle; fall back to a direct
    // write rather than leaving the temp file behind and losing the update.
    await writeFile(file, serialized, 'utf-8');
    await unlink(temp).catch(() => undefined);
    if (process.env.LOG_LEVEL === 'debug') {
      process.stderr.write(`[store] rename fallback for ${path.basename(file)}: ${String(error)}\n`);
    }
  }
}

/**
 * How long writes are coalesced before hitting disk.
 *
 * A run touches its record several times per target (step started, step
 * output, step finished, target finished). Re-reading and rewriting the whole
 * collection for each of those made a 20 MB runs file cost hundreds of MB of
 * allocations and disk I/O per target, which is enough to kill the process on
 * a busy machine. Batching those bursts into one write keeps the data while
 * removing the write amplification.
 */
const FLUSH_DELAY_MS = 150;

/**
 * @template T
 */
export class JsonRepository {
  /**
   * @param {string} collection File name without extension.
   * @param {{ seed?: T[], idField?: string, pretty?: boolean }} [options]
   */
  constructor(collection, options = {}) {
    this.collection = collection;
    this.file = path.join(DATA_DIR, `${collection}.json`);
    this.idField = options.idField ?? 'id';
    this.seed = options.seed ?? [];
    this.pretty = options.pretty ?? true;

    /** @type {T[] | null} */
    this.cache = null;
    this.cacheMtimeMs = null;
    this.version = 0;
    this.flushedVersion = 0;
    /** @type {ReturnType<typeof setTimeout> | null} */
    this.flushTimer = null;
    /** @type {Promise<unknown>} */
    this.mutationChain = Promise.resolve();
  }

  /**
   * Reads and parses the file, seeding it when missing.
   * @returns {Promise<{ rows: T[], mtimeMs: number }>}
   */
  async readFromDisk() {
    if (!existsSync(this.file)) {
      await atomicWrite(this.file, this.seed, this.pretty ? 2 : 0);
      const info = await stat(this.file).catch(() => null);
      return { rows: structuredClone(this.seed), mtimeMs: info?.mtimeMs ?? null };
    }

    try {
      const raw = await readFile(this.file, 'utf-8');
      const parsed = JSON.parse(raw);
      const info = await stat(this.file).catch(() => null);
      return { rows: Array.isArray(parsed) ? parsed : [], mtimeMs: info?.mtimeMs ?? null };
    } catch (error) {
      throw new Error(`The ${this.collection} store is unreadable: ${error instanceof Error ? error.message : 'unknown error'}`);
    }
  }

  /** @returns {Promise<T[]>} */
  async readAll() {
    if (!this.cache) {
      const loaded = await this.readFromDisk();
      this.cache = loaded.rows;
      this.cacheMtimeMs = loaded.mtimeMs;
      return this.cache;
    }

    // Pick up edits made outside this process. Skipped while local changes are
    // still waiting to be flushed, or the stale disk copy would replace them.
    if (this.version === this.flushedVersion) {
      let changed = !existsSync(this.file);
      if (!changed) {
        const info = await stat(this.file).catch(() => null);
        changed = !info || info.mtimeMs !== this.cacheMtimeMs;
      }
      if (changed) {
        const loaded = await this.readFromDisk();
        this.cache = loaded.rows;
        this.cacheMtimeMs = loaded.mtimeMs;
      }
    }

    return this.cache;
  }

  /**
   * Applies an in-memory mutation in order, then schedules a batched flush.
   * @template R
   * @param {(rows: T[]) => { next?: T[], result: R, changed: boolean }} fn
   * @returns {Promise<R>}
   */
  async mutate(fn) {
    const previous = this.mutationChain;
    /** @type {() => void} */
    let release = () => {};
    this.mutationChain = new Promise((resolve) => {
      release = () => resolve(undefined);
    });

    await previous.catch(() => undefined);
    try {
      const rows = await this.readAll();
      const outcome = fn(rows);
      if (outcome.changed && outcome.next) {
        this.cache = outcome.next;
        this.version += 1;
        this.scheduleFlush();
      }
      return outcome.result;
    } finally {
      release();
    }
  }

  scheduleFlush() {
    if (this.flushTimer) return;
    this.flushTimer = setTimeout(() => {
      this.flushTimer = null;
      this.flush().catch((error) => {
        process.stderr.write(
          `[store] failed to write ${path.basename(this.file)}: ${error instanceof Error ? error.message : String(error)}\n`,
        );
      });
    }, FLUSH_DELAY_MS);
  }

  async flush() {
    if (this.flushedVersion >= this.version || !this.cache) return;

    const targetVersion = this.version;
    const snapshot = this.cache;
    await enqueue(this.file, async () => {
      await atomicWrite(this.file, snapshot, this.pretty ? 2 : 0);
      if (targetVersion > this.flushedVersion) this.flushedVersion = targetVersion;
      const info = await stat(this.file).catch(() => null);
      if (info) this.cacheMtimeMs = info.mtimeMs;
    });

    if (this.flushedVersion < this.version) this.scheduleFlush();
  }

  /**
   * @param {Record<string, unknown>} [filters]
   * @returns {Promise<T[]>}
   */
  async findAll(filters) {
    const rows = await this.readAll();
    if (!filters) return rows;

    const entries = Object.entries(filters).filter(([, value]) => value !== undefined && value !== '');
    if (!entries.length) return rows;

    return rows.filter((row) =>
      entries.every(([key, value]) => {
        const actual = /** @type {Record<string, unknown>} */ (row)[key];
        if (Array.isArray(actual)) return actual.includes(value);
        return String(actual ?? '') === String(value);
      }),
    );
  }

  /**
   * @param {string} id
   * @returns {Promise<T | null>}
   */
  async findById(id) {
    const rows = await this.readAll();
    return rows.find((row) => /** @type {Record<string, unknown>} */ (row)[this.idField] === id) ?? null;
  }

  /**
   * @param {(row: T) => boolean} predicate
   * @returns {Promise<T | null>}
   */
  async findOne(predicate) {
    const rows = await this.readAll();
    return rows.find(predicate) ?? null;
  }

  /**
   * @param {T} record
   * @returns {Promise<T>}
   */
  async create(record) {
    return this.mutate((rows) => ({ next: [...rows, record], result: record, changed: true }));
  }

  /**
   * @param {T[]} records
   * @returns {Promise<T[]>}
   */
  async createMany(records) {
    return this.mutate((rows) => ({ next: [...rows, ...records], result: records, changed: true }));
  }

  /**
   * Applies an immutable updater to one record.
   * @param {string} id
   * @param {(current: T) => T} updater
   * @returns {Promise<T | null>}
   */
  async update(id, updater) {
    return this.mutate((rows) => {
      const index = rows.findIndex((row) => /** @type {Record<string, unknown>} */ (row)[this.idField] === id);
      if (index === -1) return { changed: false, result: null };

      const updated = updater(rows[index]);
      const next = [...rows.slice(0, index), updated, ...rows.slice(index + 1)];
      return { next, result: updated, changed: true };
    });
  }

  /**
   * @param {string} id
   * @returns {Promise<boolean>}
   */
  async delete(id) {
    return this.mutate((rows) => {
      const next = rows.filter((row) => /** @type {Record<string, unknown>} */ (row)[this.idField] !== id);
      if (next.length === rows.length) return { changed: false, result: false };
      return { next, result: true, changed: true };
    });
  }

  /**
   * @param {string[]} ids
   * @returns {Promise<number>}
   */
  async deleteMany(ids) {
    return this.mutate((rows) => {
      const next = rows.filter((row) => !ids.includes(String(/** @type {Record<string, unknown>} */ (row)[this.idField])));
      return { next, result: rows.length - next.length, changed: true };
    });
  }

  /** Replaces the whole collection. Used by seeding and reset. */
  async replaceAll(records) {
    return this.mutate(() => ({ next: records, result: records, changed: true }));
  }

  async count() {
    const rows = await this.readAll();
    return rows.length;
  }
}

/**
 * Single-document store for things there is exactly one of, like settings.
 * @template T
 */
export class JsonDocument {
  /**
   * @param {string} name
   * @param {T} defaults
   */
  constructor(name, defaults) {
    this.name = name;
    this.file = path.join(DATA_DIR, `${name}.json`);
    this.defaults = defaults;
  }

  /** @returns {Promise<T>} */
  async read() {
    if (!existsSync(this.file)) {
      await atomicWrite(this.file, this.defaults);
      return structuredClone(this.defaults);
    }

    try {
      const raw = await readFile(this.file, 'utf-8');
      return { ...this.defaults, ...JSON.parse(raw) };
    } catch {
      return structuredClone(this.defaults);
    }
  }

  /**
   * @param {(current: T) => T} updater
   * @returns {Promise<T>}
   */
  async update(updater) {
    return /** @type {Promise<T>} */ (
      enqueue(this.file, async () => {
        const current = await this.read();
        const next = updater(current);
        await atomicWrite(this.file, next);
        return next;
      })
    );
  }
}

export { DATA_DIR };
