import { Link } from "react-router";
import { Button } from "../components/ui/button";
import { Home } from "lucide-react";

export function NotFound() {
  return (
    <div className="flex flex-col items-center justify-center min-h-[60vh] text-center space-y-6">
      <div
        className="animate-slide-up-fade"
        style={{ animationDuration: "180ms" }}
      >
        <div className="text-8xl font-black text-gradient-brand mb-4 select-none">404</div>
        <div className="space-y-2">
          <h2 className="text-2xl font-bold">Page Not Found</h2>
          <p className="text-muted-foreground max-w-sm mx-auto">
            The page you&apos;re looking for doesn&apos;t exist or has been moved.
          </p>
        </div>
      </div>

      <Button
        asChild
        size="lg"
        className="bg-gradient-brand text-white hover:opacity-90 transition-all active:scale-95"
      >
        <Link to="/">
          <Home className="size-4 mr-2" />
          Back to Home
        </Link>
      </Button>
    </div>
  );
}
