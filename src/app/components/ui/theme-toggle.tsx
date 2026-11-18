import { Moon, Sun } from "lucide-react";
import { useTheme } from "../../hooks/useTheme";
import { Button } from "./button";

export function ThemeToggle() {
  const { resolvedTheme, setTheme } = useTheme();

  const toggle = () => setTheme(resolvedTheme === "dark" ? "light" : "dark");

  return (
    <Button
      variant="ghost"
      size="icon"
      onClick={toggle}
      aria-label={resolvedTheme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
      className="rounded-full transition-all duration-250 hover:bg-primary/10 hover:text-primary"
    >
      {resolvedTheme === "dark" ? (
        <Sun className="size-4 transition-transform duration-250 rotate-0 hover:rotate-12" />
      ) : (
        <Moon className="size-4 transition-transform duration-250" />
      )}
    </Button>
  );
}
