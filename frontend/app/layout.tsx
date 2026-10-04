import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'EcoTwin-XAI | Spatial Change Intelligence',
  description:
    'Explainable, uncertainty-aware satellite change detection and conservation planning platform. Built on OSCD Sentinel-2 imagery with Siamese U-Net, Grad-CAM, and MC Dropout.',
  keywords: ['satellite', 'change detection', 'explainable AI', 'conservation', 'Sentinel-2'],
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="" />
        <link
          href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap"
          rel="stylesheet"
        />
      </head>
      <body>{children}</body>
    </html>
  );
}
