import { FilterCondition, MetadataFilter, PayloadMap, PayloadValue } from '../shared/types';

function extractScalar(val: PayloadValue | undefined): string | number | boolean | string[] | null {
  if (!val || val.type === 'null') return null;
  return val.value;
}

function evaluateCondition(payload: PayloadMap, cond: FilterCondition): boolean {
  const actual = extractScalar(payload[cond.field]);

  switch (cond.op) {
    case 'eq':
      if (actual === null) return cond.value === '' || cond.value === null;
      return String(actual).toLowerCase() === String(cond.value).toLowerCase();

    case 'neq':
      if (actual === null) return true;
      return String(actual).toLowerCase() !== String(cond.value).toLowerCase();

    case 'gt':
    case 'gte':
    case 'lt':
    case 'lte': {
      const aNum = typeof actual === 'number' ? actual : Number(actual);
      const bNum = typeof cond.value === 'number' ? cond.value : Number(cond.value);
      if (Number.isNaN(aNum) || Number.isNaN(bNum) || actual === null) return false;
      if (cond.op === 'gt') return aNum > bNum;
      if (cond.op === 'gte') return aNum >= bNum;
      if (cond.op === 'lt') return aNum < bNum;
      return aNum <= bNum;
    }

    case 'contains': {
      if (actual === null) return false;
      const needle = String(cond.value).toLowerCase();
      if (Array.isArray(actual)) {
        return actual.some((item) => item.toLowerCase().includes(needle));
      }
      return String(actual).toLowerCase().includes(needle);
    }

    case 'in': {
      if (actual === null) return false;
      const list = Array.isArray(cond.value)
        ? cond.value.map((v) => String(v).toLowerCase())
        : String(cond.value)
            .split(',')
            .map((v) => v.trim().toLowerCase())
            .filter(Boolean);
      if (Array.isArray(actual)) {
        return actual.some((item) => list.includes(item.toLowerCase()));
      }
      return list.includes(String(actual).toLowerCase());
    }

    default:
      return false;
  }
}

export function matchesMetadataFilter(
  payload: PayloadMap,
  filter: MetadataFilter | undefined
): boolean {
  if (!filter || !Array.isArray(filter.conditions) || filter.conditions.length === 0) return true;
  const validConditions = filter.conditions.filter(
    (c): c is FilterCondition => Boolean(c && typeof c.field === 'string' && typeof c.op === 'string')
  );
  if (validConditions.length === 0) return true;
  if (filter.combinator === 'or') {
    return validConditions.some((c) => evaluateCondition(payload, c));
  }
  return validConditions.every((c) => evaluateCondition(payload, c));
}
