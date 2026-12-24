import { useCallback, useEffect, useState } from "react";
import {
  clearAuthToken,
  getAuthToken,
  setAuthToken,
  setUnauthorizedHandler,
} from "../services/api";
import {
  fetchCurrentUser,
  loginUser,
  logoutUser,
  registerUser,
} from "../services/authService";
import { AuthContext } from "./AuthContext";

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [initializing, setInitializing] = useState(() => Boolean(getAuthToken()));

  const handleClearSession = useCallback(() => {
    clearAuthToken();
    setUser(null);
  }, []);

  useEffect(() => {
    setUnauthorizedHandler(handleClearSession);
    return () => setUnauthorizedHandler(null);
  }, [handleClearSession]);

  useEffect(() => {
    const token = getAuthToken();
    if (!token) {
      return undefined;
    }

    let cancelled = false;
    fetchCurrentUser()
      .then((me) => {
        if (!cancelled) {
          setUser(me);
        }
      })
      .catch(() => {
        if (!cancelled) {
          handleClearSession();
        }
      })
      .finally(() => {
        if (!cancelled) {
          setInitializing(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [handleClearSession]);

  const login = useCallback(async ({ email, password }) => {
    const result = await loginUser({ email, password });
    setAuthToken(result.access_token);
    setUser(result.user);
    return result.user;
  }, []);

  const register = useCallback(async ({ email, password }) => {
    const result = await registerUser({ email, password });
    setAuthToken(result.access_token);
    setUser(result.user);
    return result.user;
  }, []);

  const logout = useCallback(async () => {
    try {
      if (getAuthToken()) {
        await logoutUser();
      }
    } catch {
      // Ignore network/401 errors during logout cleanup.
    } finally {
      handleClearSession();
    }
  }, [handleClearSession]);

  return (
    <AuthContext.Provider
      value={{
        user,
        initializing,
        isAuthenticated: Boolean(user),
        login,
        register,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}
