import React, { useEffect } from "react";
import { Link, useRouteError } from "react-router";
import { Button } from "./ui/button";
import { AlertTriangle, RefreshCw, Home, ChevronDown } from "lucide-react";

// ── Error fallback UI ─────────────────────────────────────────────────────────
export function ErrorFallback({
  error,
  onReset,
}: {
  error: unknown;
  onReset?: () => void;
}) {
  const message =
    error instanceof Error
      ? error.message
      : typeof error === "string"
      ? error
      : "An unexpected error occurred on this page.";

  const stack = error instanceof Error ? error.stack : undefined;

  return (
    <div className="min-h-[60vh] flex items-center justify-center p-6">
      <div
        className="max-w-md w-full space-y-6 text-center"
        role="alert"
        aria-live="assertive"
      >
        {/* Icon */}
        <div className="mx-auto size-16 bg-red-100 dark:bg-red-950/40 rounded-full flex items-center justify-center">
          <AlertTriangle className="size-8 text-red-600 dark:text-red-400" />
        </div>

        {/* Title & message */}
        <div className="space-y-2">
          <h2 className="text-xl font-bold text-foreground">
            Something went wrong on this page
          </h2>
          <p className="text-sm text-muted-foreground leading-relaxed">
            {message}
          </p>
        </div>

        {/* Actions */}
        <div className="flex flex-wrap gap-3 justify-center">
          {onReset && (
            <Button
              onClick={onReset}
              className="bg-gradient-brand text-white hover:opacity-90 active:scale-95 transition-all"
            >
              <RefreshCw className="size-4 mr-2" />
              Reload
            </Button>
          )}
          <Button
            onClick={() => window.location.reload()}
            variant="outline"
            className="border-border/70 hover:border-primary/40 hover:text-primary hover:bg-primary/5 active:scale-95 transition-all"
          >
            <RefreshCw className="size-4 mr-2" />
            Hard Reload
          </Button>
          <Button
            asChild
            variant="outline"
            className="border-border/70 hover:border-primary/40 hover:text-primary hover:bg-primary/5 active:scale-95 transition-all"
          >
            <Link to="/">
              <Home className="size-4 mr-2" />
              Back to Home
            </Link>
          </Button>
        </div>

        {/* Collapsible stack trace */}
        {stack && (
          <details className="text-left mt-4 group">
            <summary className="cursor-pointer text-xs text-muted-foreground flex items-center gap-1 select-none
                                hover:text-foreground transition-colors">
              <ChevronDown className="size-3 transition-transform group-open:rotate-180" />
              Error details
            </summary>
            <pre className="mt-2 p-3 bg-muted/60 border border-border/50 rounded-lg text-[11px]
                            font-mono text-muted-foreground overflow-auto max-h-48 whitespace-pre-wrap
                            break-words text-left">
              {stack}
            </pre>
          </details>
        )}
      </div>
    </div>
  );
}

// ── Class-based ErrorBoundary ─────────────────────────────────────────────────
// React does not support function-component error boundaries (as of React 19).
interface Props {
  children: React.ReactNode;
}
interface State {
  error: Error | null;
}

export class ErrorBoundary extends React.Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    // Always log to the console regardless of environment
    console.error("[ErrorBoundary] Caught error:", error, info);
  }

  handleReset = () => {
    this.setState({ error: null });
  };

  render() {
    if (this.state.error) {
      return (
        <ErrorFallback error={this.state.error} onReset={this.handleReset} />
      );
    }
    return this.props.children;
  }
}

export function RouteErrorBoundary() {
  const error = useRouteError();
  useEffect(() => {
    console.error("[RouteErrorBoundary] Caught route error:", error);
  }, [error]);

  return <ErrorFallback error={error} onReset={() => window.location.reload()} />;
}

