import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  FlaskConical,
  Gauge,
  HardDrive,
  Layers,
  List,
  Menu,
  Moon,
  Plus,
  RotateCcw,
  Save,
  Search,
  Sun,
  Terminal,
  Trash2,
  X,
} from 'lucide-react';
import { collkalApi } from './api';
import { ApiExplorerPanel } from './components/ApiExplorerPanel';
import { BenchmarkPanel } from './components/BenchmarkPanel';
import { LabPanel } from './components/LabPanel';
import { NewCollectionModal } from './components/NewCollectionModal';
import { PixelWordmark } from './components/PixelWordmark';
import { PointsPanel } from './components/PointsPanel';
import { SearchPanel } from './components/SearchPanel';
import { StoragePanel } from './components/StoragePanel';
import {
  CollectionConfig,
  CollectionExportSnapshot,
  CompactionReport,
  DatabaseStateResponse,
  DurabilityLevel,
  LivePointInspection,
} from './shared/types';

type WorkspaceTab = 'search' | 'points' | 'storage' | 'benchmark' | 'lab' | 'api';

export default function App() {
  const [dbState, setDbState] = useState<DatabaseStateResponse | null>(null);
  const [selectedName, setSelectedName] = useState<string>('');
  const [points, setPoints] = useState<LivePointInspection[]>([]);
  const [version, setVersion] = useState(0);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('search');
  const [isNewModalOpen, setIsNewModalOpen] = useState(false);
  const [lastCompaction, setLastCompaction] = useState<CompactionReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [notice, setNotice] = useState<{ kind: 'info' | 'error'; text: string } | null>(null);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [showWordmark, setShowWordmark] = useState(true);
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    try {
      return window.localStorage.getItem('collkal-theme') === 'dark';
    } catch {
      return false;
    }
  });

  useEffect(() => {
    if (typeof document === 'undefined') return;
    document.documentElement.classList.toggle('dark', darkMode);
    try {
      window.localStorage.setItem('collkal-theme', darkMode ? 'dark' : 'light');
    } catch {
      // Ignore storage restrictions
    }
  }, [darkMode]);

  const loadPointsFor = useCallback(async (name: string) => {
    if (!name) {
      setPoints([]);
      return;
    }
    try {
      const res = await collkalApi.getPoints(name);
      setPoints(res.points);
    } catch {
      setPoints([]);
    }
  }, []);

  const refreshAll = useCallback(
    async (preferredCollection?: string) => {
      try {
        const state = await collkalApi.getState();
        setDbState(state);
        const names = state.collections.map((c) => c.name);
        const target =
          preferredCollection && names.includes(preferredCollection)
            ? preferredCollection
            : names.includes('knowledge-base')
              ? 'knowledge-base'
              : (names[0] ?? '');
        setSelectedName(target);
        await loadPointsFor(target);
        setVersion((v) => v + 1);
      } catch (err) {
        setNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) });
      } finally {
        setLoading(false);
      }
    },
    [loadPointsFor]
  );

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  const handleSelectCollection = async (name: string) => {
    setSelectedName(name);
    setLastCompaction(null);
    await loadPointsFor(name);
    setVersion((v) => v + 1);
  };

  const activeCollection = useMemo(() => {
    if (!dbState) return null;
    return (
      dbState.collections.find((c) => c.name === selectedName) ??
      dbState.collections[0] ??
      null
    );
  }, [dbState, selectedName]);

  const handleCreateCollection = async (config: CollectionConfig) => {
    const res = await collkalApi.createCollection(config);
    setDbState(res.state);
    setSelectedName(config.name);
    setPoints([]);
    setLastCompaction(null);
    setVersion((v) => v + 1);
    setNotice({
      kind: 'info',
      text: `Created collection "${config.name}" (dim=${config.dimension}, metric=${config.metric}, index=${config.index}).`,
    });
  };

  const handleDropCollection = async (name: string) => {
    setBusy(true);
    try {
      const res = await collkalApi.dropCollection(name);
      setDbState(res.state);
      const nextName = res.state.collections[0]?.name ?? '';
      setSelectedName(nextName);
      await loadPointsFor(nextName);
      setVersion((v) => v + 1);
      setNotice({ kind: 'info', text: `Dropped collection "${name}" from Node.js disk.` });
    } catch (err) {
      setNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(false);
    }
  };

  const handleCheckpoint = async () => {
    setBusy(true);
    try {
      const res = await collkalApi.checkpoint();
      setDbState(res.state);
      if (activeCollection) await loadPointsFor(activeCollection.name);
      setVersion((v) => v + 1);
      setNotice({
        kind: 'info',
        text: 'Checkpoint complete: sealed unsealed overlays to binary VECTORS.bin and fsynced WAL.',
      });
    } catch (err) {
      setNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(false);
    }
  };

  const handleCloseAndReopen = async () => {
    setBusy(true);
    try {
      const res = await collkalApi.reopen();
      setDbState(res.state);
      const target =
        res.state.collections.find((c) => c.name === selectedName)?.name ??
        res.state.collections[0]?.name ??
        '';
      setSelectedName(target);
      await loadPointsFor(target);
      setVersion((v) => v + 1);
      setNotice({
        kind: 'info',
        text: `Closed and reopened Node.js database: verified CRC-32 trailers and restored ${res.state.collections.length} collection(s).`,
      });
    } catch (err) {
      setNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(false);
    }
  };

  const handleSealActive = async () => {
    if (!activeCollection) return;
    setBusy(true);
    try {
      const res = await collkalApi.seal(activeCollection.name);
      setDbState(res.state);
      setPoints(res.points);
      setVersion((v) => v + 1);
      setNotice({
        kind: 'info',
        text: res.sealed
          ? `Sealed mutable overlay of "${activeCollection.name}" into binary VECTORS.bin + CRC-32 trailer.`
          : 'Nothing unsealed to materialize.',
      });
    } catch (err) {
      setNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(false);
    }
  };

  const handleCompactActive = async () => {
    if (!activeCollection) return;
    setBusy(true);
    try {
      const res = await collkalApi.compact(activeCollection.name);
      setDbState(res.state);
      setPoints(res.points);
      setLastCompaction(res.report);
      setVersion((v) => v + 1);
      setNotice({
        kind: 'info',
        text: res.report.compacted
          ? `Compacted ${res.report.previousSegmentIds.length} segment(s) into ${res.report.rowsAfter} live rows (${res.report.tombstonesRemoved} dead/tombstone rows reclaimed).`
          : 'No sealed segments available to compact.',
      });
    } catch (err) {
      setNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(false);
    }
  };

  const handleInjectTornTail = async () => {
    if (!activeCollection) return;
    setBusy(true);
    try {
      const res = await collkalApi.injectTornWal(activeCollection.name);
      setDbState(res.state);
      setVersion((v) => v + 1);
      setNotice({
        kind: 'info',
        text: 'Appended simulated torn WAL frame on disk. Click "Close & Reopen" to verify safe recovery.',
      });
    } catch (err) {
      setNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(false);
    }
  };

  const handleDurabilityChange = async (level: DurabilityLevel) => {
    setBusy(true);
    try {
      const res = await collkalApi.setDurability(level);
      setDbState(res.state);
      setVersion((v) => v + 1);
      setNotice({ kind: 'info', text: `Updated Node.js WAL durability policy to "${level}".` });
    } catch (err) {
      setNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(false);
    }
  };

  const handleExportSnapshot = async () => {
    if (!activeCollection) return;
    setBusy(true);
    try {
      const snapshot = await collkalApi.exportCollection(activeCollection.name);
      const blob = new Blob([JSON.stringify(snapshot, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `${activeCollection.name}-snapshot.json`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      setNotice({
        kind: 'info',
        text: `Exported snapshot for "${activeCollection.name}" (${snapshot.points.length} live point(s)).`,
      });
    } catch (err) {
      setNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(false);
    }
  };

  const handleImportSnapshot = async (file: File) => {
    setBusy(true);
    try {
      const raw = JSON.parse(await file.text()) as CollectionExportSnapshot;
      const existingNames = new Set(dbState?.collections.map((c) => c.name) ?? []);
      const baseName = raw.config?.name || 'restored';
      let targetName = baseName;
      if (existingNames.has(targetName)) {
        targetName = `${baseName}-restored-${Date.now().toString(36).slice(-4)}`;
      }
      const res = await collkalApi.importCollectionSnapshot(raw, targetName);
      setDbState(res.state);
      setSelectedName(res.collection.name);
      await loadPointsFor(res.collection.name);
      setVersion((v) => v + 1);
      setNotice({
        kind: 'info',
        text: `Restored "${res.collection.name}" with ${res.restoredPoints} point(s) from snapshot.`,
      });
    } catch (err) {
      setNotice({ kind: 'error', text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(false);
    }
  };

  const navItems: Array<{ id: WorkspaceTab; label: string; icon: typeof Search }> = [
    { id: 'search', label: 'Search', icon: Search },
    { id: 'points', label: 'Points', icon: List },
    { id: 'storage', label: 'Storage & WAL', icon: HardDrive },
    { id: 'lab', label: 'Lab', icon: FlaskConical },
    { id: 'benchmark', label: 'Benchmark', icon: Gauge },
    { id: 'api', label: 'API & QuickStart', icon: Terminal },
  ];

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      {/* Mobile Drawer Backdrop */}
      {mobileNavOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-950/50 lg:hidden"
          onClick={() => setMobileNavOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Left Sidebar (fixed drawer on mobile, static on lg+) */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-64 shrink-0 bg-white border-r border-slate-200 flex flex-col transform transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileNavOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="h-14 px-5 bg-white dark:bg-[#eaff00] flex items-center justify-between border-b border-slate-200">
          <div className="flex items-center min-w-0">
            <PixelWordmark
              variant="compact"
              darkMode={darkMode}
              onClick={() => setShowWordmark(true)}
            />
          </div>
          <button
            type="button"
            onClick={() => setMobileNavOpen(false)}
            className="lg:hidden p-1 text-slate-500 hover:text-slate-900"
            aria-label="Close navigation"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-3 border-b border-slate-200">
          <div className="px-2 pb-1.5 text-xs font-medium text-slate-500">Workspace</div>
          <nav className="space-y-0.5" aria-label="Workspace views">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setActiveTab(item.id);
                    setMobileNavOpen(false);
                  }}
                  className={`w-full flex items-center gap-2.5 px-2.5 py-2 text-sm font-medium rounded-md transition-colors whitespace-nowrap ${
                    active
                      ? 'bg-blue-50 text-blue-700'
                      : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                  }`}
                >
                  <Icon className="w-4 h-4 shrink-0" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="flex-1 p-3 bg-white dark:bg-[#010101] overflow-y-auto">
          <div className="px-2 pb-2 flex items-center justify-between">
            <span className="text-xs font-medium text-slate-500">Collections</span>
            <button
              type="button"
              onClick={() => setIsNewModalOpen(true)}
              className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 hover:text-blue-800 transition-colors whitespace-nowrap"
            >
              <Plus className="w-3.5 h-3.5" />
              New
            </button>
          </div>

          {loading ? (
            <div className="px-2 py-4 text-xs text-slate-400">Loading collections...</div>
          ) : !dbState || dbState.collections.length === 0 ? (
            <div className="px-2 py-4 text-xs text-slate-500">
              No collections on disk. Create one to start indexing vectors.
            </div>
          ) : (
            <div className="space-y-1">
              {dbState.collections.map((coll) => {
                const selected = activeCollection?.name === coll.name;
                return (
                  <div
                    key={coll.name}
                    className={`group flex items-center justify-between rounded-md px-2.5 py-2 transition-colors ${
                      selected
                        ? 'bg-slate-100 text-slate-900'
                        : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => void handleSelectCollection(coll.name)}
                      className="flex-1 min-w-0 text-left"
                    >
                      <div className="font-mono text-xs font-semibold truncate">{coll.name}</div>
                      <div className="text-[11px] text-slate-500 font-mono tabular-nums mt-0.5">
                        {coll.config.dimension}d · {coll.config.index} · {coll.liveCount} pts
                      </div>
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void handleDropCollection(coll.name)}
                      className="opacity-0 group-hover:opacity-100 p-1 text-slate-400 hover:text-red-600 transition-opacity"
                      title={`Drop ${coll.name}`}
                      aria-label={`Drop collection ${coll.name}`}
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Node.js Runtime Info */}
        {dbState && (
          <div className="p-4 border-t border-slate-200 text-xs text-slate-500 space-y-1 font-mono tabular-nums">
            <div className="text-slate-700 font-medium">Node {dbState.runtime.nodeVersion}</div>
            <div>
              {dbState.runtime.platform}/{dbState.runtime.arch} · {dbState.runtime.rssMB} MB RSS
            </div>
            <div>durability: {dbState.config.durability}</div>
          </div>
        )}
      </aside>

      {/* Main Content */}
      <div className="flex-1 min-w-0 flex flex-col bg-slate-50 dark:bg-[#000eff]">
        <header className="h-14 px-4 sm:px-6 bg-white dark:bg-[#0050ff] border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-3 sm:gap-8 shrink-0">
          <div className="flex items-center gap-2 text-sm text-slate-500 min-w-0">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              className="lg:hidden p-1.5 -ml-1 text-slate-600 hover:text-slate-900 rounded-md hover:bg-slate-100"
              aria-label="Open navigation menu"
            >
              <Menu className="w-5 h-5" />
            </button>
            <span className="font-medium text-slate-900 whitespace-nowrap hidden sm:inline">Node.js Engine</span>
            <span aria-hidden="true" className="hidden sm:inline">/</span>
            <span className="font-mono text-slate-700 truncate">
              {activeCollection ? activeCollection.name : 'No collection'}
            </span>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setDarkMode((prev) => !prev)}
              className="inline-flex items-center justify-center p-2 text-slate-600 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors shrink-0"
              aria-label={darkMode ? 'Switch to light mode' : 'Switch to dark mode'}
              title={darkMode ? 'Light mode' : 'Dark mode'}
            >
              {darkMode ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleCloseAndReopen()}
              className="inline-flex items-center gap-1.5 px-2.5 sm:px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Close &amp; Reopen</span>
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleCheckpoint()}
              className="inline-flex items-center gap-1.5 px-3 sm:px-4 py-2 text-xs font-medium text-white bg-slate-900 dark:bg-blue-600 rounded-md hover:bg-slate-800 dark:hover:bg-blue-700 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              <Save className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Checkpoint</span>
            </button>
          </div>
        </header>

        <main className="flex-1 p-6 max-w-6xl w-full mx-auto space-y-6">
          {showWordmark && (
            <PixelWordmark
              variant="showcase"
              darkMode={darkMode}
              onDismiss={() => setShowWordmark(false)}
            />
          )}

          {notice && (
            <div
              className={`px-4 py-2.5 text-xs rounded-md border flex items-center justify-between gap-4 ${
                notice.kind === 'error'
                  ? 'bg-red-50 border-red-200 text-red-800'
                  : 'bg-blue-50 border-blue-200 text-blue-900'
              }`}
            >
              <span>{notice.text}</span>
              <button
                type="button"
                onClick={() => setNotice(null)}
                className="text-xs font-medium underline shrink-0"
              >
                Dismiss
              </button>
            </div>
          )}

          {activeTab === 'benchmark' ? (
            <BenchmarkPanel />
          ) : activeTab === 'api' ? (
            <ApiExplorerPanel activeCollection={activeCollection} />
          ) : loading ? (
            <div className="bg-white border border-slate-200 rounded-lg p-12 text-center text-sm text-slate-500">
              Connecting to Collkal Node.js server...
            </div>
          ) : !activeCollection || !dbState ? (
            <div className="bg-white border border-slate-200 rounded-lg p-12 text-center space-y-4">
              <Layers className="w-8 h-8 text-slate-400 mx-auto" />
              <div>
                <h2 className="text-base font-semibold text-slate-900">No Collection Selected</h2>
                <p className="text-sm text-slate-500 mt-1 max-w-md mx-auto">
                  Create a Flat or HNSW vector collection on the Node.js engine to start indexing points.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setIsNewModalOpen(true)}
                className="inline-flex items-center gap-1.5 px-4 py-2 text-sm font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 transition-colors"
              >
                <Plus className="w-4 h-4" />
                Create First Collection
              </button>
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-baseline justify-between gap-4 pb-2 border-b border-slate-200">
                <div>
                  <h1 className="text-xl font-semibold text-slate-900 font-mono">
                    {activeCollection.name}
                  </h1>
                  <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 mt-1 font-mono tabular-nums">
                    <span>dim={activeCollection.config.dimension}</span>
                    <span aria-hidden="true">·</span>
                    <span>metric={activeCollection.config.metric}</span>
                    <span aria-hidden="true">·</span>
                    <span>index={activeCollection.config.index}</span>
                    {activeCollection.hnswStats && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span>
                          M={activeCollection.hnswStats.m} / levels={activeCollection.hnswStats.maxLevel + 1}
                        </span>
                      </>
                    )}
                    <span aria-hidden="true">·</span>
                    <span>
                      normalize={activeCollection.config.normalizeVectors ? 'true' : 'false'}
                    </span>
                  </div>
                </div>
                <div className="flex items-center gap-3 text-xs text-slate-600 font-mono tabular-nums">
                  <span>{activeCollection.liveCount} live</span>
                  <span aria-hidden="true">·</span>
                  <span>{activeCollection.sealedSegments.length} sealed</span>
                  <span aria-hidden="true">·</span>
                  <span>{activeCollection.mutableCount} mutable</span>
                </div>
              </div>

              {activeTab === 'search' && (
                <SearchPanel
                  collection={activeCollection}
                  points={points}
                  version={version}
                />
              )}

              {activeTab === 'points' && (
                <PointsPanel
                  collection={activeCollection}
                  points={points}
                  onUpdated={(newState, newPoints, msg) => {
                    setDbState(newState);
                    setPoints(newPoints);
                    setVersion((v) => v + 1);
                    setNotice({ kind: 'info', text: msg });
                  }}
                />
              )}

              {activeTab === 'storage' && (
                <StoragePanel
                  storagePath={dbState.storagePath}
                  dbConfig={dbState.config}
                  snapshot={activeCollection}
                  diskFiles={dbState.diskFiles}
                  lastCompaction={lastCompaction}
                  busy={busy}
                  onSeal={() => void handleSealActive()}
                  onCompact={() => void handleCompactActive()}
                  onInjectTornTail={() => void handleInjectTornTail()}
                  onReopen={() => void handleCloseAndReopen()}
                  onDurabilityChange={(lvl) => void handleDurabilityChange(lvl)}
                  onExportSnapshot={() => void handleExportSnapshot()}
                  onImportSnapshot={(file) => void handleImportSnapshot(file)}
                />
              )}

              {activeTab === 'lab' && (
                <LabPanel
                  collection={activeCollection}
                  onRolledBack={(newState, newPoints, msg) => {
                    setDbState(newState);
                    setPoints(newPoints);
                    setVersion((v) => v + 1);
                    setNotice({ kind: 'info', text: msg });
                  }}
                />
              )}
            </>
          )}
        </main>
      </div>

      <NewCollectionModal
        open={isNewModalOpen}
        onClose={() => setIsNewModalOpen(false)}
        onCreate={handleCreateCollection}
      />
    </div>
  );
}
