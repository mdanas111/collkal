import { FormEvent, useState } from 'react';
import { X } from 'lucide-react';
import { CollectionConfig, DistanceMetric, IndexConfig } from '../shared/types';

interface NewCollectionModalProps {
  open: boolean;
  onClose: () => void;
  onCreate: (config: CollectionConfig) => Promise<void>;
}

export function NewCollectionModal({ open, onClose, onCreate }: NewCollectionModalProps) {
  const [name, setName] = useState('');
  const [dimension, setDimension] = useState('64');
  const [metric, setMetric] = useState<DistanceMetric>('cosine');
  const [index, setIndex] = useState<IndexConfig>('hnsw');
  const [normalizeVectors, setNormalizeVectors] = useState(true);
  const [mParam, setMParam] = useState('16');
  const [efConstruction, setEfConstruction] = useState('100');
  const [efSearch, setEfSearch] = useState('48');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const parsedDim = Number.parseInt(dimension, 10);
      await onCreate({
        name: name.trim(),
        dimension: parsedDim,
        metric,
        index,
        normalizeVectors,
        hnsw:
          index === 'hnsw'
            ? {
                m: Number.parseInt(mParam, 10) || 16,
                efConstruction: Number.parseInt(efConstruction, 10) || 100,
                efSearch: Number.parseInt(efSearch, 10) || 48,
              }
            : undefined,
      });
      setName('');
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="new-collection-title"
    >
      <div className="w-full max-w-md bg-white border border-slate-200 rounded-lg shadow-lg">
        <div className="flex items-center justify-between px-5 py-4 border-b border-slate-200">
          <h2 id="new-collection-title" className="text-base font-semibold text-slate-900">
            Create Collection
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 text-slate-500 hover:text-slate-900 rounded-md hover:bg-slate-100 transition-colors"
            aria-label="Close modal"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-5 space-y-4">
          {error && (
            <div className="px-3 py-2.5 text-xs text-red-800 bg-red-50 border border-red-200 rounded-md">
              {error}
            </div>
          )}

          <div>
            <label htmlFor="coll-name" className="block text-xs font-medium text-slate-700 mb-1.5">
              Collection Name
            </label>
            <input
              id="coll-name"
              type="text"
              required
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="articles-64d"
              className="w-full px-3 py-2 text-sm font-mono bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-blue-600"
            />
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div>
              <label htmlFor="coll-dim" className="block text-xs font-medium text-slate-700 mb-1.5">
                Dimension
              </label>
              <input
                id="coll-dim"
                type="number"
                min={1}
                max={4096}
                required
                value={dimension}
                onChange={(e) => setDimension(e.target.value)}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-blue-600"
              />
            </div>

            <div>
              <label htmlFor="coll-metric" className="block text-xs font-medium text-slate-700 mb-1.5">
                Distance Metric
              </label>
              <select
                id="coll-metric"
                value={metric}
                onChange={(e) => setMetric(e.target.value as DistanceMetric)}
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-blue-600"
              >
                <option value="cosine">cosine (1 - cos)</option>
                <option value="l2">l2 (Euclidean)</option>
                <option value="l2Squared">l2Squared</option>
                <option value="innerProduct">innerProduct (-dot)</option>
              </select>
            </div>
          </div>

          <div>
            <label htmlFor="coll-index" className="block text-xs font-medium text-slate-700 mb-1.5">
              Index Type
            </label>
            <select
              id="coll-index"
              value={index}
              onChange={(e) => setIndex(e.target.value as IndexConfig)}
              className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-blue-600"
            >
              <option value="flat">flat (Exact brute-force scan)</option>
              <option value="hnsw">hnsw (Approximate graph index)</option>
            </select>
          </div>

          {index === 'hnsw' && (
            <div className="grid grid-cols-3 gap-3 p-3 bg-slate-50 border border-slate-200 rounded-md">
              <div>
                <label htmlFor="hnsw-m" className="block text-[11px] font-medium text-slate-600 mb-1">
                  M (links)
                </label>
                <input
                  id="hnsw-m"
                  type="number"
                  min={4}
                  max={64}
                  value={mParam}
                  onChange={(e) => setMParam(e.target.value)}
                  className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded"
                />
              </div>
              <div>
                <label htmlFor="hnsw-efc" className="block text-[11px] font-medium text-slate-600 mb-1">
                  efConstruct
                </label>
                <input
                  id="hnsw-efc"
                  type="number"
                  min={16}
                  max={512}
                  value={efConstruction}
                  onChange={(e) => setEfConstruction(e.target.value)}
                  className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded"
                />
              </div>
              <div>
                <label htmlFor="hnsw-efs" className="block text-[11px] font-medium text-slate-600 mb-1">
                  efSearch
                </label>
                <input
                  id="hnsw-efs"
                  type="number"
                  min={8}
                  max={512}
                  value={efSearch}
                  onChange={(e) => setEfSearch(e.target.value)}
                  className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded"
                />
              </div>
            </div>
          )}

          <label className="flex items-start gap-2.5 cursor-pointer pt-1">
            <input
              type="checkbox"
              checked={normalizeVectors}
              onChange={(e) => setNormalizeVectors(e.target.checked)}
              className="mt-0.5 h-4 w-4 rounded border-slate-300 text-blue-600 focus:ring-blue-600"
            />
            <span className="text-xs text-slate-700 leading-relaxed">
              <strong className="font-medium text-slate-900">L2-normalize vectors</strong> on upsert
              and query (rejects zero vectors; standard for cosine similarity).
            </span>
          </label>

          <div className="flex items-center justify-end gap-2 pt-3 border-t border-slate-100">
            <button
              type="button"
              onClick={onClose}
              className="px-4 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              {submitting ? 'Creating...' : 'Create Collection'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
