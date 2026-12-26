import { ChangeEvent, useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileText,
  HardDrive,
  Layers,
  Minimize2,
  RotateCcw,
  Stethoscope,
  Upload,
} from 'lucide-react';
import { collkalApi } from '../api';
import { formatHexCrc32 } from '../engine/crc32';
import {
  CollectionSnapshot,
  CompactionReport,
  DatabaseConfig,
  DiskFileEntry,
  DurabilityLevel,
  WalDoctorReport,
} from '../shared/types';

interface StoragePanelProps {
  storagePath: string;
  dbConfig: DatabaseConfig;
  snapshot: CollectionSnapshot;
  diskFiles: DiskFileEntry[];
  lastCompaction: CompactionReport | null;
  busy: boolean;
  onSeal: () => void;
  onCompact: () => void;
  onInjectTornTail: () => void;
  onReopen: () => void;
  onDurabilityChange: (level: DurabilityLevel) => void;
  onExportSnapshot: () => void;
  onImportSnapshot: (file: File) => void;
}

export function StoragePanel({
  storagePath,
  dbConfig,
  snapshot,
  diskFiles,
  lastCompaction,
  busy,
  onSeal,
  onCompact,
  onInjectTornTail,
  onReopen,
  onDurabilityChange,
  onExportSnapshot,
  onImportSnapshot,
}: StoragePanelProps) {
  const handleSnapshotUpload = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) onImportSnapshot(file);
    e.target.value = '';
  };
  const [selectedFilePath, setSelectedFilePath] = useState<string>(
    diskFiles[0]?.path ?? 'DB_META.json'
  );
  const [doctorReport, setDoctorReport] = useState<WalDoctorReport | null>(null);
  const [doctorBusy, setDoctorBusy] = useState(false);
  const [doctorError, setDoctorError] = useState<string | null>(null);

  useEffect(() => {
    setDoctorReport(null);
    setDoctorError(null);
  }, [snapshot.name]);

  const handleRunDoctor = async () => {
    setDoctorBusy(true);
    setDoctorError(null);
    try {
      const rep = await collkalApi.getWalDoctor(snapshot.name);
      setDoctorReport(rep);
    } catch (err) {
      setDoctorError(err instanceof Error ? err.message : String(err));
    } finally {
      setDoctorBusy(false);
    }
  };

  const selectedFile =
    diskFiles.find((f) => f.path === selectedFilePath) ?? diskFiles[0] ?? null;

  const durabilityLevels: DurabilityLevel[] = ['relaxed', 'balanced', 'strict'];

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Disk Segments, Compaction &amp; WAL Durability
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Real filesystem root: <span className="font-mono text-slate-700">{storagePath}</span>
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onSeal}
              disabled={busy || !snapshot.hasUnsealedData}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0"
            >
              <Layers className="w-3.5 h-3.5" />
              Seal Overlay
            </button>
            <button
              type="button"
              onClick={onCompact}
              disabled={busy || (snapshot.sealedSegments.length === 0 && !snapshot.hasUnsealedData)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-emerald-800 bg-emerald-50 border border-emerald-200 rounded-md hover:bg-emerald-100 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0"
            >
              <Minimize2 className="w-3.5 h-3.5" />
              Compact Segments
            </button>
            <button
              type="button"
              onClick={onInjectTornTail}
              disabled={busy}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-amber-800 bg-amber-50 border border-amber-200 rounded-md hover:bg-amber-100 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0"
            >
              <AlertTriangle className="w-3.5 h-3.5" />
              Simulate Torn WAL
            </button>
            <button
              type="button"
              onClick={onExportSnapshot}
              disabled={busy}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-800 border border-slate-300 dark:border-slate-700 rounded-md hover:bg-slate-50 dark:hover:bg-slate-700 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              Export JSON
            </button>
            <label className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-800 border border-slate-300 dark:border-slate-700 rounded-md hover:bg-slate-50 dark:hover:bg-slate-700 cursor-pointer whitespace-nowrap shrink-0">
              <Upload className="w-3.5 h-3.5" />
              Restore JSON
              <input
                type="file"
                accept=".json"
                className="hidden"
                onChange={handleSnapshotUpload}
              />
            </label>
            <button
              type="button"
              onClick={onReopen}
              disabled={busy}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-800 border border-slate-300 dark:border-slate-700 rounded-md hover:bg-slate-50 dark:hover:bg-slate-700 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Close &amp; Reopen
            </button>
          </div>
        </div>

        {/* Metrics row */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-4 border-t border-slate-100">
          <div>
            <div className="text-xs text-slate-500">MANIFEST Generation</div>
            <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
              {snapshot.manifest.generation}
            </div>
            <div className="text-xs text-slate-500 font-mono tabular-nums">
              walEpoch={snapshot.manifest.walEpoch}
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Sealed Segments</div>
            <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
              {snapshot.sealedSegments.length}
            </div>
            <div className="text-xs text-slate-500 font-mono tabular-nums">
              nextId={snapshot.nextSegmentId}
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Mutable Overlay</div>
            <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
              {snapshot.mutableCount}
            </div>
            <div className="text-xs text-slate-500">
              {snapshot.hasUnsealedData ? 'Unsealed changes' : 'Clean'}
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">WAL Frames</div>
            <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
              {snapshot.walRecords.length}
            </div>
            <div className="text-xs text-slate-500 font-mono tabular-nums">
              {snapshot.unsyncedWalCount} unsynced
            </div>
          </div>
        </div>

        {/* Last compaction report */}
        {lastCompaction && lastCompaction.compacted && (
          <div className="px-3.5 py-2.5 text-xs bg-emerald-50 border border-emerald-200 rounded-md text-emerald-900 flex flex-wrap items-center gap-x-4 gap-y-1">
            <span className="font-semibold">Compaction Complete:</span>
            <span className="font-mono tabular-nums">
              [{lastCompaction.previousSegmentIds.join(', ')}] →{' '}
              {lastCompaction.newSegmentId ? `seg-${String(lastCompaction.newSegmentId).padStart(6, '0')}` : 'empty'}
            </span>
            <span className="font-mono tabular-nums">
              rows: {lastCompaction.rowsBefore} → {lastCompaction.rowsAfter}
            </span>
            <span className="font-mono tabular-nums">
              purged: {lastCompaction.tombstonesRemoved}
            </span>
            <span className="font-mono tabular-nums">
              VECTORS.bin: {lastCompaction.bytesBefore}B → {lastCompaction.bytesAfter}B
            </span>
            <span className="font-mono tabular-nums">
              {lastCompaction.elapsedMs.toFixed(2)} ms
            </span>
          </div>
        )}

        {/* Durability selector */}
        <div className="flex flex-wrap items-center justify-between gap-4 pt-4 border-t border-slate-100">
          <div>
            <div className="text-xs font-medium text-slate-900">WAL fsync Durability Policy</div>
            <div className="text-xs text-slate-500 mt-0.5">
              {dbConfig.durability === 'strict' &&
                'strict: calls os.fsync on every upsert/delete batch before responding.'}
              {dbConfig.durability === 'balanced' &&
                'balanced: group-fsyncs at 64 records, checkpoint, or clean database close.'}
              {dbConfig.durability === 'relaxed' &&
                'relaxed: writes WAL to OS page cache; fsyncs on checkpoint or close.'}
            </div>
          </div>
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
            {durabilityLevels.map((lvl) => (
              <button
                key={lvl}
                type="button"
                disabled={busy}
                onClick={() => onDurabilityChange(lvl)}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  dbConfig.durability === lvl
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {lvl}
              </button>
            ))}
          </div>
        </div>

        {(snapshot.recoveryReport.loadedSegments > 0 ||
          snapshot.recoveryReport.replayedRecords > 0 ||
          snapshot.recoveryReport.truncatedTornTail) && (
          <div className="px-3.5 py-2.5 text-xs bg-slate-50 border border-slate-200 rounded-md text-slate-700 flex flex-wrap items-center gap-x-4 gap-y-1">
            <span className="font-semibold text-slate-900">Last Open Recovery:</span>
            <span className="font-mono tabular-nums">
              segments={snapshot.recoveryReport.loadedSegments}
            </span>
            <span className="font-mono tabular-nums">
              crc32_verified={snapshot.recoveryReport.verifiedChecksums}
            </span>
            <span className="font-mono tabular-nums">
              wal_replayed={snapshot.recoveryReport.replayedRecords}
            </span>
            {snapshot.recoveryReport.truncatedTornTail && (
              <span className="text-amber-700 font-medium">
                Torn WAL tail truncated safely
              </span>
            )}
          </div>
        )}
      </div>

      {/* Sealed Segments & WAL Log */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        <div className="xl:col-span-7 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">
              Sealed Binary Segments (MANIFEST.json)
            </h3>
            <span className="text-xs text-slate-500 font-mono tabular-nums">
              {snapshot.sealedSegments.length} active
            </span>
          </div>

          {snapshot.sealedSegments.length === 0 ? (
            <div className="px-5 py-8 text-center text-xs text-slate-500">
              No sealed segments yet. Click &ldquo;Seal Overlay&rdquo; to write a binary VECTORS.bin file with IEEE CRC-32 trailer.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
                    <th className="py-2.5 px-4">Segment</th>
                    <th className="py-2.5 px-4 text-right">Rows (Live)</th>
                    <th className="py-2.5 px-4 text-right">VECTORS.bin</th>
                    <th className="py-2.5 px-4">Vectors CRC-32</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-xs font-mono">
                  {snapshot.sealedSegments.map((seg) => (
                    <tr key={seg.id} className="hover:bg-slate-50/70">
                      <td className="py-2.5 px-4 font-semibold text-slate-900">
                        seg-{String(seg.id).padStart(6, '0')}
                      </td>
                      <td className="py-2.5 px-4 text-right tabular-nums text-slate-700">
                        {seg.rowCount} ({seg.liveRowCount})
                      </td>
                      <td className="py-2.5 px-4 text-right tabular-nums text-slate-600">
                        {seg.meta.vectorBytes} B
                      </td>
                      <td className="py-2.5 px-4 text-slate-600 tabular-nums">
                        {formatHexCrc32(seg.meta.vectorsCrc32)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="xl:col-span-5 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">Write-Ahead Log (wal.log)</h3>
            <span className="text-xs text-slate-500 font-mono tabular-nums">
              {snapshot.walRecords.length} frame{snapshot.walRecords.length === 1 ? '' : 's'}
            </span>
          </div>

          {snapshot.walRecords.length === 0 ? (
            <div className="px-5 py-8 text-center text-xs text-slate-500">
              WAL is empty (reclaimed after last seal).
            </div>
          ) : (
            <div className="max-h-72 overflow-y-auto divide-y divide-slate-100">
              {snapshot.walRecords.map((rec, idx) => (
                <div
                  key={`${rec.kind}-${rec.timestamp}-${idx}`}
                  className="px-4 py-2.5 text-xs flex items-center justify-between gap-3"
                >
                  <div className="min-w-0">
                    {rec.kind === 'corruptedTail' ? (
                      <div className="font-mono font-semibold text-red-700 truncate">
                        corruptedTail ({rec.rawBytes})
                      </div>
                    ) : (
                      <div className="font-mono text-slate-900 truncate">
                        <span className="font-semibold">{rec.kind}</span>
                        {rec.kind === 'upsert' && ` · id="${rec.id}"`}
                        {rec.kind === 'delete' && ` · ids=[${rec.ids.join(', ')}]`}
                        {rec.kind === 'sealSegmentV2' && ` · seg=${rec.payload.segmentId}`}
                      </div>
                    )}
                    {rec.kind !== 'corruptedTail' && (
                      <div className="font-mono text-[11px] text-slate-500 tabular-nums mt-0.5">
                        crc32={formatHexCrc32(rec.crc32)} · {rec.synced ? 'fsynced' : 'buffered'}
                      </div>
                    )}
                  </div>
                  <span className="font-mono text-[11px] text-slate-400 tabular-nums shrink-0">
                    #{idx + 1}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* WAL & Segment Doctor */}
      <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-2">
            <Stethoscope className="w-4 h-4 text-slate-600" />
            <div>
              <h3 className="text-sm font-semibold text-slate-900">WAL &amp; Segment Doctor</h3>
              <p className="text-xs text-slate-500">
                Audits <span className="font-mono">wal.log</span> CRC-32 frames, manifest links, segment binaries, and leftover temp files.
              </p>
            </div>
          </div>
          <button
            type="button"
            disabled={doctorBusy || busy}
            onClick={() => void handleRunDoctor()}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
          >
            <Stethoscope className="w-3.5 h-3.5" />
            {doctorBusy ? 'Auditing...' : 'Run Doctor'}
          </button>
        </div>

        {doctorError && (
          <div className="px-3 py-2 text-xs text-red-800 bg-red-50 border border-red-200 rounded-md">
            {doctorError}
          </div>
        )}

        {doctorReport && (
          <div className="space-y-4 pt-3 border-t border-slate-100">
            <div className="flex flex-wrap items-center gap-4 text-xs font-mono">
              <span
                className={`inline-flex items-center gap-1.5 font-semibold ${
                  doctorReport.status === 'healthy'
                    ? 'text-emerald-700'
                    : doctorReport.status === 'warning'
                      ? 'text-amber-700'
                      : 'text-red-700'
                }`}
              >
                {doctorReport.status === 'healthy' ? (
                  <CheckCircle2 className="w-3.5 h-3.5" />
                ) : (
                  <AlertTriangle className="w-3.5 h-3.5" />
                )}
                {doctorReport.status.toUpperCase()}
              </span>
              <span className="text-slate-600">
                manifest_gen={doctorReport.manifestGeneration}
              </span>
              <span className="text-slate-600">
                wal_ok={doctorReport.walRecords}
              </span>
              <span className={doctorReport.walCorruptLines > 0 ? 'text-amber-700 font-semibold' : 'text-slate-600'}>
                wal_bad={doctorReport.walCorruptLines}
              </span>
              <span className="text-slate-600">
                size={doctorReport.totalBytes} B
              </span>
              <span className="text-slate-400 ml-auto">{doctorReport.checkedAt}</span>
            </div>

            {doctorReport.segments.length > 0 && (
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs font-mono">
                  <thead className="text-slate-500 border-b border-slate-200">
                    <tr>
                      <th className="py-1.5 pr-3">Segment</th>
                      <th className="py-1.5 pr-3 text-right">Rows</th>
                      <th className="py-1.5 pr-3 text-right">Tombstones</th>
                      <th className="py-1.5 pr-3 text-right">VECTORS.bin</th>
                      <th className="py-1.5">CRC-32</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 tabular-nums">
                    {doctorReport.segments.map((seg) => (
                      <tr key={seg.segmentId}>
                        <td className="py-1.5 pr-3 font-semibold text-slate-900">
                          seg-{String(seg.segmentId).padStart(6, '0')}
                        </td>
                        <td className="py-1.5 pr-3 text-right text-slate-700">{seg.rowCount}</td>
                        <td className="py-1.5 pr-3 text-right text-slate-600">{seg.tombstones}</td>
                        <td className="py-1.5 pr-3 text-right text-slate-600">{seg.vectorBytes} B</td>
                        <td className={`py-1.5 font-semibold ${seg.crcValid ? 'text-emerald-700' : 'text-red-700'}`}>
                          {seg.crcValid ? 'valid' : 'FAILED'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {doctorReport.issues.length > 0 ? (
              <div className="space-y-1.5">
                {doctorReport.issues.map((issue, i) => (
                  <div
                    key={`${issue.scope}-${i}`}
                    className={`px-3 py-2 text-xs rounded-md border font-mono ${
                      issue.severity === 'error'
                        ? 'bg-red-50 border-red-200 text-red-800'
                        : 'bg-amber-50 border-amber-200 text-amber-800'
                    }`}
                  >
                    <span className="font-semibold uppercase mr-2">{issue.severity}</span>
                    <span className="text-slate-600 mr-2">{issue.scope}:</span>
                    <span className="font-sans">{issue.message}</span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-xs text-emerald-700">
                No WAL, manifest, CRC-32, or orphan segment issues detected.
              </p>
            )}
          </div>
        )}
      </div>

      {/* Disk File Explorer */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2">
            <HardDrive className="w-4 h-4 text-slate-500" />
            <h3 className="text-sm font-semibold text-slate-900">Disk File Inspector</h3>
          </div>
          <span className="text-xs text-slate-500 font-mono tabular-nums">
            {diskFiles.length} file{diskFiles.length === 1 ? '' : 's'} on disk
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
          <div className="lg:col-span-5 max-h-80 overflow-y-auto divide-y divide-slate-100">
            {diskFiles.map((file) => {
              const active = selectedFile?.path === file.path;
              return (
                <button
                  key={file.path}
                  type="button"
                  onClick={() => setSelectedFilePath(file.path)}
                  className={`w-full text-left px-4 py-2.5 flex items-center justify-between gap-2 transition-colors ${
                    active ? 'bg-blue-50/70 text-blue-900' : 'hover:bg-slate-50 text-slate-700'
                  }`}
                >
                  <span className="inline-flex items-center gap-2 min-w-0 font-mono text-xs truncate">
                    <FileText className="w-3.5 h-3.5 shrink-0 text-slate-400" />
                    <span className="truncate">{file.path}</span>
                  </span>
                  <span className="font-mono text-[11px] text-slate-400 tabular-nums shrink-0">
                    {file.bytes} B
                  </span>
                </button>
              );
            })}
          </div>

          <div className="lg:col-span-7 bg-slate-50 p-4 max-h-80 overflow-auto">
            {selectedFile ? (
              <pre className="text-xs font-mono text-slate-800 whitespace-pre-wrap break-words leading-relaxed">
                {selectedFile.content}
              </pre>
            ) : (
              <div className="text-xs text-slate-500">Select a file to inspect its contents.</div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
