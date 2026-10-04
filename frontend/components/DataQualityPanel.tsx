'use client';

import React from 'react';
import type { ValidationResult } from '@/lib/api';

interface DataQualityPanelProps {
  validation: ValidationResult | null;
  loading?: boolean;
}

function CheckRow({
  label,
  status,
  detail,
}: {
  label: string;
  status: 'ok' | 'warn' | 'fail' | 'loading' | 'pending';
  detail?: string;
}) {
  const icons = { ok: '✓', warn: '⚠', fail: '✗', loading: '●', pending: '○' };
  const colors = {
    ok: '#10b981',
    warn: '#f59e0b',
    fail: '#ef4444',
    loading: '#00d4ff',
    pending: '#64748b',
  };
  return (
    <div style={{
      display: 'flex',
      alignItems: 'flex-start',
      gap: 12,
      padding: '8px 0',
      borderBottom: '1px solid rgba(255,255,255,0.05)',
    }}>
      <span style={{
        color: colors[status],
        fontWeight: 700,
        fontSize: 14,
        minWidth: 16,
        flexShrink: 0,
        marginTop: 1,
        animation: status === 'loading' ? 'pulse-glow 1.5s ease-in-out infinite' : 'none',
      }}>
        {icons[status]}
      </span>
      <div style={{ flex: 1 }}>
        <div style={{ fontSize: 13, color: '#f0f4ff', fontWeight: 500 }}>{label}</div>
        {detail && (
          <div style={{ fontSize: 11, color: colors[status], marginTop: 2, lineHeight: 1.4 }}>
            {detail}
          </div>
        )}
      </div>
    </div>
  );
}

export default function DataQualityPanel({ validation, loading }: DataQualityPanelProps) {
  if (loading) {
    return (
      <div style={{
        background: 'rgba(13,22,48,0.7)',
        border: '1px solid rgba(255,255,255,0.08)',
        borderRadius: 12,
        padding: 20,
      }}>
        <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: 2, color: '#64748b', marginBottom: 16, textTransform: 'uppercase' }}>
          Data Quality
        </div>
        {['Before image', 'After image', 'Required bands', 'Dimensions', 'Spatial metadata', 'Missing values'].map(l => (
          <CheckRow key={l} label={l} status="loading" detail="Checking…" />
        ))}
      </div>
    );
  }

  if (!validation) {
    return (
      <div style={{
        background: 'rgba(13,22,48,0.7)',
        border: '1px solid rgba(255,255,255,0.08)',
        borderRadius: 12,
        padding: 20,
      }}>
        <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: 2, color: '#64748b', marginBottom: 16, textTransform: 'uppercase' }}>
          Data Quality
        </div>
        <div style={{ color: '#64748b', fontSize: 13 }}>Upload and validate images to see quality report.</div>
      </div>
    );
  }

  // Parse checks from validation result
  const beforeMeta = (validation.before as Record<string, unknown>)?.meta as Record<string, unknown> | undefined;
  const afterMeta = (validation.after as Record<string, unknown>)?.meta as Record<string, unknown> | undefined;
  const beforeArray = (validation.before as Record<string, unknown>)?.array as Record<string, unknown> | undefined;
  const afterArray = (validation.after as Record<string, unknown>)?.array as Record<string, unknown> | undefined;
  const compat = validation.compatibility as Record<string, unknown>;
  const bandInfoB = (validation.band_info as Record<string, unknown>)?.before as Record<string, unknown> | undefined;
  const bandInfoA = (validation.band_info as Record<string, unknown>)?.after as Record<string, unknown> | undefined;

  const hasErrors = validation.errors && validation.errors.length > 0;

  // Before image
  const beforeStatus = hasErrors && validation.errors.some(e => e.code.includes('BEFORE') || e.code === 'READ_ERROR') ? 'fail'
    : beforeMeta ? 'ok' : 'fail';
  const beforeDetail = beforeMeta
    ? `${beforeMeta.width}×${beforeMeta.height} px, ${beforeMeta.n_bands} bands`
    : validation.errors.find(e => e.message.toLowerCase().includes('before'))?.message;

  // After image
  const afterStatus = hasErrors && validation.errors.some(e => e.code.includes('AFTER')) ? 'fail'
    : afterMeta ? 'ok' : 'fail';
  const afterDetail = afterMeta
    ? `${afterMeta.width}×${afterMeta.height} px, ${afterMeta.n_bands} bands`
    : validation.errors.find(e => e.message.toLowerCase().includes('after'))?.message;

  // Bands
  const bandsStatus = bandInfoB && bandInfoA ? 'ok' : hasErrors ? 'fail' : 'pending';
  const bandsDetail = bandInfoB
    ? `${bandInfoB.detection_method as string} — B02, B03, B04, B08 available`
    : validation.errors.find(e => e.code.includes('BAND'))?.message;

  // Dimensions
  const dimsStatus = compat?.dimensions_compatible ? 'ok' : hasErrors && validation.errors.some(e => e.code === 'DIMENSION_MISMATCH') ? 'fail' : 'pending';
  const dimsDetail = compat?.dimensions_compatible
    ? `${(compat.shape as number[])?.[0]}×${(compat.shape as number[])?.[1]} pixels — compatible`
    : validation.errors.find(e => e.code === 'DIMENSION_MISMATCH')?.message;

  // Spatial metadata
  const lBounds = validation.leaflet_bounds || (compat?.leaflet_bounds as [[number, number], [number, number]] | undefined);
  const spatialStatus = compat?.crs ? 'ok' : compat?.crs_warning ? 'warn' : 'warn';
  let spatialDetail = (compat?.crs as string) ?? (compat?.crs_warning as string) ?? 'No CRS metadata — spatial alignment unverified';
  if (compat?.crs && lBounds) {
    spatialDetail = `${compat.crs} · Lat ${lBounds[0][0].toFixed(3)}° to ${lBounds[1][0].toFixed(3)}°, Lon ${lBounds[0][1].toFixed(3)}° to ${lBounds[1][1].toFixed(3)}°`;
  }

  // Missing values
  const nanB = (beforeArray?.nan_pct as number) ?? 0;
  const nanA = (afterArray?.nan_pct as number) ?? 0;
  const maxNan = Math.max(nanB, nanA);
  const nanStatus = maxNan > 10 ? 'warn' : maxNan > 0 ? 'warn' : 'ok';
  const nanDetail = maxNan > 0 ? `Before: ${nanB.toFixed(2)}% nodata, After: ${nanA.toFixed(2)}% nodata` : 'No missing values detected';

  const overallColors = { good: '#10b981', warning: '#f59e0b', unsupported: '#ef4444', unknown: '#64748b' };
  const overallStatus = validation.overall_status as keyof typeof overallColors;

  return (
    <div style={{
      background: 'rgba(13,22,48,0.7)',
      border: `1px solid ${validation.valid ? 'rgba(16,185,129,0.3)' : 'rgba(239,68,68,0.3)'}`,
      borderRadius: 12,
      padding: 20,
    }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
        <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: 2, color: '#64748b', textTransform: 'uppercase' }}>
          Data Quality
        </div>
        <div style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: 6,
          padding: '3px 10px',
          borderRadius: 20,
          fontSize: 11,
          fontWeight: 700,
          letterSpacing: 0.5,
          textTransform: 'uppercase',
          background: `${overallColors[overallStatus]}22`,
          color: overallColors[overallStatus],
          border: `1px solid ${overallColors[overallStatus]}44`,
        }}>
          {overallStatus.toUpperCase()}
        </div>
      </div>

      <CheckRow label="Before image" status={beforeStatus} detail={beforeDetail} />
      <CheckRow label="After image" status={afterStatus} detail={afterDetail} />
      <CheckRow label="Required bands (B02/B03/B04/B08)" status={bandsStatus} detail={bandsDetail} />
      <CheckRow label="Spatial dimensions" status={dimsStatus} detail={dimsDetail} />
      <CheckRow label="Spatial metadata" status={spatialStatus} detail={spatialDetail} />
      <CheckRow label="Missing values" status={nanStatus} detail={nanDetail} />

      {/* Errors */}
      {validation.errors.length > 0 && (
        <div style={{ marginTop: 12, padding: 12, background: 'rgba(239,68,68,0.08)', borderRadius: 8, border: '1px solid rgba(239,68,68,0.2)' }}>
          {validation.errors.map((e, i) => (
            <div key={i} style={{ fontSize: 12, color: '#ef4444', lineHeight: 1.5 }}>
              {e.message}
            </div>
          ))}
        </div>
      )}

      {/* Warnings */}
      {validation.warnings.length > 0 && (
        <div style={{ marginTop: 12 }}>
          {validation.warnings.map((w, i) => (
            <div key={i} style={{ fontSize: 11, color: '#f59e0b', padding: '4px 0', lineHeight: 1.4 }}>
              ⚠ {w}
            </div>
          ))}
        </div>
      )}

      {validation.valid && (
        <div style={{ marginTop: 12, fontSize: 12, color: '#10b981', fontWeight: 600 }}>
          {validation.summary_message}
        </div>
      )}
    </div>
  );
}
