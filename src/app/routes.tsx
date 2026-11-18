import { createBrowserRouter } from "react-router";
import { lazy, Suspense } from "react";
import { Layout } from "./components/layout";
import { ErrorBoundary, RouteErrorBoundary } from "./components/ErrorBoundary";

// Route-level code splitting
const HomePage     = lazy(() => import("./pages/home").then(m => ({ default: m.HomePage })));
const UploadPage   = lazy(() => import("./pages/upload").then(m => ({ default: m.UploadPage })));
const AnalysisPage = lazy(() => import("./pages/analysis").then(m => ({ default: m.AnalysisPage })));
const HistoryPage  = lazy(() => import("./pages/history").then(m => ({ default: m.HistoryPage })));
const DatabasePage = lazy(() => import("./pages/database").then(m => ({ default: m.DatabasePage })));
const NotFound     = lazy(() => import("./pages/not-found").then(m => ({ default: m.NotFound })));

function PageSuspense({ children }: { children: React.ReactNode }) {
  return (
    <ErrorBoundary>
      <Suspense
        fallback={
          <div className="flex items-center justify-center min-h-[60vh]">
            <div className="flex flex-col items-center gap-4">
              <div className="size-10 rounded-full border-4 border-primary/20 border-t-primary animate-spin" />
              <p className="text-sm text-muted-foreground">Loading…</p>
            </div>
          </div>
        }
      >
        {children}
      </Suspense>
    </ErrorBoundary>
  );
}

export const router = createBrowserRouter([
  {
    path: "/",
    Component: Layout,
    errorElement: <RouteErrorBoundary />,
    children: [
      { index: true,              element: <PageSuspense><HomePage /></PageSuspense> },
      { path: "upload",           element: <PageSuspense><UploadPage /></PageSuspense> },
      { path: "analysis/:id",     element: <PageSuspense><AnalysisPage /></PageSuspense> },
      { path: "history",          element: <PageSuspense><HistoryPage /></PageSuspense> },
      { path: "database",         element: <PageSuspense><DatabasePage /></PageSuspense> },
      { path: "*",                element: <PageSuspense><NotFound /></PageSuspense> },
    ],
  },
]);
