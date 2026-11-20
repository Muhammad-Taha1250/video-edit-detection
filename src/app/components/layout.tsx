import { Outlet, Link, useLocation } from "react-router";
import { useState, useEffect, useRef } from "react";
import { Video, Upload, History, Home, Database } from "lucide-react";
import { ThemeToggle } from "./ui/theme-toggle";
import { Button } from "./ui/button";

/*
 * LAYOUT STRUCTURE
 * ─────────────────────────────────────────────────────────────────
 * html / body   — no overflow restrictions (Safari-safe)
 * #fixed-bg     — position:fixed, inset:0, z-index:-1
 *                 Static radial-gradient background; never affects layout flow.
 * #scroll-root  — min-height:100dvh (100vh fallback), flex column
 *                 overflow-x:clip (NOT overflow-x:hidden — that breaks Safari
 *                 position:sticky inside a scroll container).
 * header        — sticky top:0 z-index:50
 * main          — flex:1, container
 * footer        — mt-auto
 *
 * When the browser tab is hidden, a `.tab-hidden` class is toggled on <html>
 * which pauses all CSS animations via animation-play-state:paused (see theme.css).
 * ─────────────────────────────────────────────────────────────────
 */

const navItems = [
  { path: "/",         label: "Home",     icon: Home },
  { path: "/upload",   label: "Upload",   icon: Upload },
  { path: "/history",  label: "History",  icon: History },
  { path: "/database", label: "Database", icon: Database },
];

export function Layout() {
  const location = useLocation();
  const [scrolled, setScrolled] = useState(false);
  const [prevPath, setPrevPath] = useState(location.pathname);
  const [animKey, setAnimKey] = useState(0);
  const indicatorRef = useRef<HTMLDivElement>(null);
  const navRef = useRef<HTMLDivElement>(null);

  // Scroll-based header shrink
  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 12);
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  // Pause CSS animations when tab is hidden (save GPU)
  useEffect(() => {
    const onVisibility = () => {
      document.documentElement.classList.toggle("tab-hidden", document.hidden);
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => document.removeEventListener("visibilitychange", onVisibility);
  }, []);

  // Route transition: bump animKey on path change
  useEffect(() => {
    if (location.pathname !== prevPath) {
      setPrevPath(location.pathname);
      setAnimKey(k => k + 1);
    }
  }, [location.pathname, prevPath]);

  // Animated active tab indicator
  useEffect(() => {
    if (!navRef.current || !indicatorRef.current) return;
    const activeBtn = navRef.current.querySelector<HTMLElement>("[data-active='true']");
    if (!activeBtn) {
      indicatorRef.current.style.opacity = "0";
      return;
    }
    const navRect = navRef.current.getBoundingClientRect();
    const btnRect = activeBtn.getBoundingClientRect();
    indicatorRef.current.style.opacity = "1";
    indicatorRef.current.style.left   = `${btnRect.left - navRect.left}px`;
    indicatorRef.current.style.width  = `${btnRect.width}px`;
    indicatorRef.current.style.height = `${btnRect.height}px`;
  }, [location.pathname]);

  return (
    <>
      {/* Fixed background layer — position:fixed so it never contributes to layout height */}
      <div
        aria-hidden="true"
        style={{
          position: "fixed",
          inset: 0,
          zIndex: -1,
          pointerEvents: "none",
          backgroundImage: "var(--gradient-mesh-1), var(--gradient-mesh-2), var(--gradient-mesh-3)",
          backgroundColor: "var(--background)",
        }}
      />

      {/* Scroll root — overflow-x:clip is Safari-safe; overflow-x:hidden breaks sticky */}
      <div
        style={{ minHeight: "100dvh", overflowX: "clip" }}
        className="flex flex-col"
      >
      {/* ── Sticky glass header ──────────────────────────────────── */}
      <header
        className={`sticky top-0 z-50 w-full transition-all duration-250 ease-out
          ${scrolled
            ? "py-2 glass shadow-md"
            : "py-4 bg-background/80 backdrop-blur-sm border-b border-border/50"
          }`}
      >
        <div className="container mx-auto px-4">
          <div className="flex items-center justify-between gap-4">
            {/* Logo */}
            <Link
              to="/"
              className="flex items-center gap-2.5 group focus-visible:outline-2 focus-visible:outline-ring rounded-lg"
              aria-label="VideoGuard home"
            >
              <div className="bg-gradient-brand p-2 rounded-xl shadow-sm
                              group-hover:shadow-glow transition-all duration-250">
                <Video className="size-5 text-white" />
              </div>
              <div className="leading-none">
                <div className="font-bold text-base tracking-tight">VideoGuard</div>
                <div className="text-[11px] text-muted-foreground">Frame Detection System</div>
              </div>
            </Link>

            {/* Nav */}
            <nav
              className="relative flex items-center gap-1"
              ref={navRef}
              aria-label="Main navigation"
            >
              {/* Sliding active indicator */}
              <div
                ref={indicatorRef}
                aria-hidden="true"
                className="absolute top-0 rounded-lg bg-primary/10
                           transition-all duration-250 ease-out pointer-events-none opacity-0"
                style={{ transition: "left 250ms cubic-bezier(0.34,1.56,0.64,1), width 250ms cubic-bezier(0.34,1.56,0.64,1), opacity 150ms" }}
              />

              {navItems.map((item) => {
                const Icon = item.icon;
                const isActive =
                  item.path === "/"
                    ? location.pathname === "/"
                    : location.pathname.startsWith(item.path);

                return (
                  <Button
                    key={item.path}
                    asChild
                    variant="ghost"
                    size="sm"
                    data-active={isActive}
                    className={`relative z-10 transition-all duration-150
                      ${isActive
                        ? "text-primary font-semibold"
                        : "text-muted-foreground hover:text-foreground"
                      }`}
                  >
                    <Link to={item.path}>
                      <Icon className="size-4 mr-1.5" />
                      <span className="hidden sm:inline">{item.label}</span>
                    </Link>
                  </Button>
                );
              })}
            </nav>

            {/* Theme toggle */}
            <ThemeToggle />
          </div>
        </div>
      </header>

      {/* ── Page content with route transition ──────────────────── */}
      <main className="flex-1 container mx-auto px-4 py-8">
        <div
          key={animKey}
          className="animate-slide-up-fade"
          style={{ animationDuration: "180ms" }}
        >
          <Outlet />
        </div>
      </main>

      {/* ── Footer ──────────────────────────────────────────────── */}
      <footer className="border-t border-border/50 bg-background/60 backdrop-blur-sm py-6 mt-auto">
        <div className="container mx-auto px-4 text-center text-sm text-muted-foreground">
          <p>© 2026 VideoGuard — Experimental Video Edit Detection System.</p>
        </div>
      </footer>
    </div>
    </>
  );
}
