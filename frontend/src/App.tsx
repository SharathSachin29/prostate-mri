import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppProvider } from "./context/AppContext";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { Layout } from "./components/Layout";
import { DashboardPage } from "./pages/DashboardPage";
import { DatasetExplorerPage } from "./pages/DatasetExplorerPage";
import { ImageViewerPage } from "./pages/ImageViewerPage";
import { SegmentationStudioPage } from "./pages/SegmentationStudioPage";
import { TTAMonitorPage } from "./pages/TTAMonitorPage";
import { SafetyCentrePage } from "./pages/SafetyCentrePage";
import { ModelComparisonPage } from "./pages/ModelComparisonPage";
import { AnalyticsPage } from "./pages/AnalyticsPage";
import { ExperimentHistoryPage } from "./pages/ExperimentHistoryPage";
import { SettingsDocsPage } from "./pages/SettingsDocsPage";

export const App: React.FC = () => {
  return (
    <ErrorBoundary>
      <AppProvider>
        <BrowserRouter>
          <Layout>
            <Routes>
              <Route path="/" element={<DashboardPage />} />
              <Route path="/datasets" element={<DatasetExplorerPage />} />
              <Route path="/viewer" element={<ImageViewerPage />} />
              <Route path="/studio" element={<SegmentationStudioPage />} />
              <Route path="/tta" element={<TTAMonitorPage />} />
              <Route path="/safety" element={<SafetyCentrePage />} />
              <Route path="/comparison" element={<ModelComparisonPage />} />
              <Route path="/analytics" element={<AnalyticsPage />} />
              <Route path="/history" element={<ExperimentHistoryPage />} />
              <Route path="/settings" element={<SettingsDocsPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </Layout>
        </BrowserRouter>
      </AppProvider>
    </ErrorBoundary>
  );
};

export default App;
