'use client';

import React, { useEffect, useRef, useState } from 'react';
import type { Hotspot } from '@/lib/api';

interface GeoLeafletMapProps {
  bounds?: [[number, number], [number, number]] | null;
  imageSrc?: string | null;
  crs?: string | null;
  opacity?: number;
  hotspots?: Hotspot[];
  selectedHotspot?: Hotspot | null;
  onSelectHotspot?: (hs: Hotspot) => void;
  title?: string;
  height?: number | string;
}

export default function GeoLeafletMap({
  bounds,
  imageSrc,
  crs,
  opacity = 0.75,
  hotspots = [],
  selectedHotspot,
  onSelectHotspot,
  title = 'Geographic Map Overlay',
  height = 420,
}: GeoLeafletMapProps) {
  const mapContainerRef = useRef<HTMLDivElement>(null);
  const mapInstanceRef = useRef<any>(null);
  const overlayRef = useRef<any>(null);
  const bboxLayerRef = useRef<any>(null);
  const markersLayerRef = useRef<any>(null);

  const [baseLayer, setBaseLayer] = useState<'satellite' | 'osm'>('satellite');
  const [mapOpacity, setMapOpacity] = useState(opacity);
  const [leafletLoaded, setLeafletLoaded] = useState(false);

  // Load Leaflet CSS and JS
  useEffect(() => {
    let isMounted = true;

    async function initLeaflet() {
      if (typeof window === 'undefined') return;

      // Ensure CSS is loaded
      if (!document.getElementById('leaflet-css')) {
        const link = document.createElement('link');
        link.id = 'leaflet-css';
        link.rel = 'stylesheet';
        link.href = 'https://unpkg.com/leaflet@1.9.4/dist/leaflet.css';
        document.head.appendChild(link);
      }

      const L = (await import('leaflet')).default;
      if (!isMounted || !mapContainerRef.current) return;

      if (!mapInstanceRef.current) {
        // Initial center
        const defaultCenter: [number, number] = bounds
          ? [(bounds[0][0] + bounds[1][0]) / 2, (bounds[0][1] + bounds[1][1]) / 2]
          : [0, 0];

        const map = L.map(mapContainerRef.current, {
          center: defaultCenter,
          zoom: bounds ? 13 : 2,
          attributionControl: false,
        });

        // Add tile layer
        const tileUrl =
          baseLayer === 'satellite'
            ? 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
            : 'https://{s}.tile.openstreetmap.org/{z}/{y}/{x}.png';

        const tiles = L.tileLayer(tileUrl, { maxZoom: 19 }).addTo(map);
        (map as any)._currentTiles = tiles;

        mapInstanceRef.current = map;
        setLeafletLoaded(true);

        if (bounds) {
          map.fitBounds(bounds, { padding: [20, 20] });
        }
      }
    }

    initLeaflet();

    return () => {
      isMounted = false;
      if (mapInstanceRef.current) {
        mapInstanceRef.current.remove();
        mapInstanceRef.current = null;
      }
    };
  }, []);

  // Update base tiles
  useEffect(() => {
    if (!mapInstanceRef.current) return;
    const map = mapInstanceRef.current;
    import('leaflet').then(({ default: L }) => {
      if (map._currentTiles) {
        map.removeLayer(map._currentTiles);
      }
      const tileUrl =
        baseLayer === 'satellite'
          ? 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
          : 'https://{s}.tile.openstreetmap.org/{z}/{y}/{x}.png';
      const newTiles = L.tileLayer(tileUrl, { maxZoom: 19 }).addTo(map);
      map._currentTiles = newTiles;
    });
  }, [baseLayer]);

  // Update image overlay and footprint
  useEffect(() => {
    if (!mapInstanceRef.current || !bounds) return;
    const map = mapInstanceRef.current;

    import('leaflet').then(({ default: L }) => {
      // Remove old overlay
      if (overlayRef.current) {
        map.removeLayer(overlayRef.current);
        overlayRef.current = null;
      }
      // Remove old bbox
      if (bboxLayerRef.current) {
        map.removeLayer(bboxLayerRef.current);
        bboxLayerRef.current = null;
      }

      // Add image overlay
      if (imageSrc) {
        overlayRef.current = L.imageOverlay(imageSrc, bounds, {
          opacity: mapOpacity,
          interactive: false,
        }).addTo(map);
      }

      // Add glowing cyan scene boundary
      bboxLayerRef.current = L.rectangle(bounds, {
        color: '#00d4ff',
        weight: 2,
        fill: false,
        dashArray: '4, 4',
      }).addTo(map);

      map.fitBounds(bounds, { padding: [15, 15] });
    });
  }, [imageSrc, bounds, leafletLoaded]);

  // Update overlay opacity
  useEffect(() => {
    if (overlayRef.current) {
      overlayRef.current.setOpacity(mapOpacity);
    }
  }, [mapOpacity]);

  // Update hotspot markers
  useEffect(() => {
    if (!mapInstanceRef.current || !bounds) return;
    const map = mapInstanceRef.current;

    import('leaflet').then(({ default: L }) => {
      if (markersLayerRef.current) {
        map.removeLayer(markersLayerRef.current);
        markersLayerRef.current = null;
      }

      if (!hotspots.length) return;

      const group = L.featureGroup();
      const [south, west] = bounds[0];
      const [north, east] = bounds[1];
      const latSpan = north - south;
      const lonSpan = east - west;

      hotspots.slice(0, 15).forEach((hs) => {
        // Approximate lat/lon from relative centroid or use bounds
        let lat = hs.centroid_geo ? hs.centroid_geo.y : north - (hs.centroid.row / 512) * latSpan;
        let lon = hs.centroid_geo ? hs.centroid_geo.x : west + (hs.centroid.col / 512) * lonSpan;

        // If coordinates outside WGS84 range, normalize to bounds
        if (Math.abs(lat) > 90 || Math.abs(lon) > 180) {
          lat = north - (hs.centroid.row / 512) * latSpan;
          lon = west + (hs.centroid.col / 512) * lonSpan;
        }

        const isSel = selectedHotspot?.id === hs.id;
        const marker = L.circleMarker([lat, lon], {
          radius: isSel ? 9 : 6,
          color: isSel ? '#ef4444' : '#f59e0b',
          weight: 2,
          fillColor: isSel ? '#ef4444' : '#f59e0b',
          fillOpacity: 0.8,
        });

        marker.bindTooltip(`
          <div style="font-family: sans-serif; font-size: 11px;">
            <strong>Hotspot #${hs.rank}</strong><br/>
            Prob: ${(hs.mean_change_probability * 100).toFixed(1)}%<br/>
            Area: ${hs.area_m2 ? hs.area_m2.toLocaleString() + ' m²' : hs.area_pixels + ' px'}
          </div>
        `);

        marker.on('click', () => {
          if (onSelectHotspot) onSelectHotspot(hs);
        });

        group.addLayer(marker);
      });

      group.addTo(map);
      markersLayerRef.current = group;
    });
  }, [hotspots, selectedHotspot, bounds, leafletLoaded]);

  const hasGeoCoords = bounds && bounds[0] && bounds[1];

  return (
    <div style={{
      background: 'rgba(10,15,30,0.85)',
      border: '1px solid rgba(255,255,255,0.1)',
      borderRadius: 14,
      overflow: 'hidden',
      display: 'flex',
      flexDirection: 'column',
    }}>
      {/* Top control bar */}
      <div style={{
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        padding: '10px 16px',
        background: 'rgba(13,22,48,0.9)',
        borderBottom: '1px solid rgba(255,255,255,0.06)',
        flexWrap: 'wrap',
        gap: 8,
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span style={{ fontSize: 13, fontWeight: 700, color: '#f0f4ff' }}>{title}</span>
          {hasGeoCoords ? (
            <span style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
              padding: '2px 8px',
              borderRadius: 10,
              fontSize: 10,
              fontWeight: 700,
              background: 'rgba(16,185,129,0.15)',
              color: '#10b981',
              border: '1px solid rgba(16,185,129,0.3)',
            }}>
              ✓ {crs || 'EPSG:4326'}
            </span>
          ) : (
            <span style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
              padding: '2px 8px',
              borderRadius: 10,
              fontSize: 10,
              fontWeight: 700,
              background: 'rgba(245,158,11,0.15)',
              color: '#f59e0b',
              border: '1px solid rgba(245,158,11,0.3)',
            }}>
              ⚠ Pixel Grid (No CRS)
            </span>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          {/* Opacity slider */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span style={{ fontSize: 10, color: '#64748b', fontWeight: 600 }}>OVERLAY</span>
            <input
              type="range"
              min={0.1}
              max={1.0}
              step={0.05}
              value={mapOpacity}
              onChange={(e) => setMapOpacity(parseFloat(e.target.value))}
              style={{ width: 70, accentColor: '#00d4ff' }}
            />
            <span style={{ fontSize: 10, color: '#00d4ff', width: 26, textAlign: 'right' }}>
              {Math.round(mapOpacity * 100)}%
            </span>
          </div>

          {/* Base layer toggle */}
          <div style={{ display: 'flex', gap: 2, background: 'rgba(255,255,255,0.05)', padding: 2, borderRadius: 6 }}>
            <button
              onClick={() => setBaseLayer('satellite')}
              style={{
                padding: '3px 8px',
                borderRadius: 4,
                border: 'none',
                background: baseLayer === 'satellite' ? 'rgba(0,212,255,0.25)' : 'transparent',
                color: baseLayer === 'satellite' ? '#00d4ff' : '#64748b',
                fontSize: 10,
                fontWeight: 700,
                cursor: 'pointer',
              }}
            >
              Satellite
            </button>
            <button
              onClick={() => setBaseLayer('osm')}
              style={{
                padding: '3px 8px',
                borderRadius: 4,
                border: 'none',
                background: baseLayer === 'osm' ? 'rgba(0,212,255,0.25)' : 'transparent',
                color: baseLayer === 'osm' ? '#00d4ff' : '#64748b',
                fontSize: 10,
                fontWeight: 700,
                cursor: 'pointer',
              }}
            >
              Street
            </button>
          </div>

          {/* Reset zoom */}
          {hasGeoCoords && (
            <button
              onClick={() => {
                if (mapInstanceRef.current && bounds) {
                  mapInstanceRef.current.fitBounds(bounds, { padding: [15, 15] });
                }
              }}
              style={{
                padding: '3px 8px',
                borderRadius: 4,
                border: '1px solid rgba(255,255,255,0.1)',
                background: 'rgba(255,255,255,0.04)',
                color: '#94a3b8',
                fontSize: 10,
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              Fit Bounds
            </button>
          )}
        </div>
      </div>

      {/* Map container */}
      <div
        ref={mapContainerRef}
        style={{
          width: '100%',
          height: typeof height === 'number' ? `${height}px` : height,
          background: '#0a0f1e',
          position: 'relative',
        }}
      />

      {/* Coordinate status footer */}
      {hasGeoCoords && (
        <div style={{
          padding: '6px 14px',
          background: 'rgba(10,15,30,0.95)',
          borderTop: '1px solid rgba(255,255,255,0.05)',
          fontSize: 10,
          color: '#64748b',
          display: 'flex',
          justifyContent: 'space-between',
        }}>
          <span>
            SW: {bounds[0][0].toFixed(4)}°, {bounds[0][1].toFixed(4)}°
          </span>
          <span>
            NE: {bounds[1][0].toFixed(4)}°, {bounds[1][1].toFixed(4)}°
          </span>
          <span>Overlay: Model Prediction GeoTIFF</span>
        </div>
      )}
    </div>
  );
}
