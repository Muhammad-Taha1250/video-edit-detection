import { RouterProvider } from "react-router";
import { router } from "./routes";
import { Toaster } from "./components/ui/sonner";
import { useTheme } from "./hooks/useTheme";

function App() {
  // Initialize theme from localStorage on mount
  useTheme();

  return (
    <>
      <RouterProvider router={router} />
      <Toaster richColors position="bottom-right" closeButton />
    </>
  );
}

export default App;
