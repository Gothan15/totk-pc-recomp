/* TotK-Setup.exe: starts python\pythonw.exe -m installer.gui with this exe's folder as the working directory.
   Before starting python, the launcher also applies a staged python/ self-update when
   installer/selfupdate.py left one in actualizacion\ (see apply_staged below).
   TotK-Setup.exe --play [args]: starts game\totk.exe, the game the setup built into this folder for RecompLauncher
   (recomplauncher.json "start", docs/installer.md "RecompLauncher"), in its folder with the rest of the command line
   as it came, waits for it and exits with its exit code. The launcher's guide wants the program the release ships to be
   the one it starts, never the built one. Without game\totk.exe it exits with 2, which the launcher shows as a failed
   start (its own check of "prepare.done" asks for the setup first).

   No console window. The two message strings come from the catalog (installer/text/<lang>.json, ids launcher.title and
   launcher.python_missing); tools/make_release.py writes them into launcher_text.h before it compiles this file.
   Build: llvm/bin/llvm-windres -I runtime -O coff launcher.rc -o launcher_rc.o, then
   llvm/bin/clang -O2 -mwindows launcher.c launcher_rc.o -o TotK-Setup.exe

   System DPI aware, like the window's Python process (installer/dpi.py): Windows draws the error box of fail() at the
   display's scale instead of stretching it, which it would at 125% and above. */
#include <windows.h>
#include <wchar.h>

#include "launcher_text.h"

#define LANGID_PT_BR 0x0416     /* the whole LANGID: Portugal's Portuguese stays English */
#define PATH_CHARS (MAX_PATH * 2)

/* The language of the window (installer/guilogic.py ui_language_for_langid): Brazilian Portuguese by the whole LANGID,
   the rest by the primary language (every Chinese gets Simplified Chinese), else English. */
static void fail(void)
{
    static const struct { WORD primary; const wchar_t *title, *text; } by_primary[] = {
        { LANG_RUSSIAN, LAUNCHER_TITLE_RU, LAUNCHER_PYTHON_MISSING_RU },
        { LANG_GERMAN, LAUNCHER_TITLE_DE, LAUNCHER_PYTHON_MISSING_DE },
        { LANG_FRENCH, LAUNCHER_TITLE_FR, LAUNCHER_PYTHON_MISSING_FR },
        { LANG_SPANISH, LAUNCHER_TITLE_ES, LAUNCHER_PYTHON_MISSING_ES },
        { LANG_ITALIAN, LAUNCHER_TITLE_IT, LAUNCHER_PYTHON_MISSING_IT },
        { LANG_DUTCH, LAUNCHER_TITLE_NL, LAUNCHER_PYTHON_MISSING_NL },
        { LANG_JAPANESE, LAUNCHER_TITLE_JA, LAUNCHER_PYTHON_MISSING_JA },
        { LANG_KOREAN, LAUNCHER_TITLE_KO, LAUNCHER_PYTHON_MISSING_KO },
        { LANG_VIETNAMESE, LAUNCHER_TITLE_VI, LAUNCHER_PYTHON_MISSING_VI },
        { LANG_CHINESE, LAUNCHER_TITLE_ZH_HANS, LAUNCHER_PYTHON_MISSING_ZH_HANS },
    };
    LANGID ui = GetUserDefaultUILanguage();
    const wchar_t *title = LAUNCHER_TITLE_EN, *text = LAUNCHER_PYTHON_MISSING_EN;
    if (ui == LANGID_PT_BR) {
        title = LAUNCHER_TITLE_PT_BR; text = LAUNCHER_PYTHON_MISSING_PT_BR;
    } else {
        for (size_t i = 0; i < sizeof by_primary / sizeof by_primary[0]; i++)
            if (PRIMARYLANGID(ui) == by_primary[i].primary) { title = by_primary[i].title; text = by_primary[i].text; }
    }
    MessageBoxW(NULL, text, title, MB_OK | MB_ICONERROR);
}

/* A staged python/ update (installer/selfupdate.py): the running pythonw cannot replace its own
   folder, so the verified python zip waits in actualizacion\ with an aplicar.json marker, and this
   launcher — the one program of the folder that runs before python and exits as soon as it starts —
   applies it: tar.exe (in every Windows since 10 1803) unpacks it over the folder, the staged
   manifiesto-nuevo.json takes manifiesto.json's place, and the marker goes away. The manifiesto
   moves only after the unpacking succeeded in this run: when the zip or the staged manifiesto is
   missing or corrupt, or the unpacking fails, everything stays, python starts with the old folder,
   and installer/selfupdate.py detects the incomplete update and resumes or redoes it instead of
   counting it as installed. */
static void apply_staged(const wchar_t *folder)
{
    wchar_t staging[PATH_CHARS], marker[PATH_CHARS], zip[PATH_CHARS], nuevo[PATH_CHARS],
        destino[PATH_CHARS], tar[PATH_CHARS], command[PATH_CHARS * 3 + 128];
    if (swprintf(staging, PATH_CHARS, L"%ls\\actualizacion", folder) < 0) return;
    if (swprintf(marker, PATH_CHARS, L"%ls\\aplicar.json", staging) < 0 ||
        GetFileAttributesW(marker) == INVALID_FILE_ATTRIBUTES) return;
    /* Both halves must be there before anything is touched: a marker without its zip or its
       staged manifiesto is a cancelled or corrupt update, not an installed one. */
    if (swprintf(zip, PATH_CHARS, L"%ls\\TotK-Setup-python.zip", staging) < 0 ||
        GetFileAttributesW(zip) == INVALID_FILE_ATTRIBUTES) return;
    if (swprintf(nuevo, PATH_CHARS, L"%ls\\manifiesto-nuevo.json", staging) < 0 ||
        swprintf(destino, PATH_CHARS, L"%ls\\manifiesto.json", folder) < 0 ||
        GetFileAttributesW(nuevo) == INVALID_FILE_ATTRIBUTES) return;
    {
        int applied = 0;
        if (GetSystemWindowsDirectoryW(tar, PATH_CHARS) &&
            swprintf(tar + wcslen(tar), PATH_CHARS - wcslen(tar), L"\\System32\\tar.exe") >= 0 &&
            swprintf(command, sizeof command / sizeof *command, L"\"%ls\" -xf \"%ls\" -C \"%ls\"",
                     tar, zip, folder) >= 0) {
            STARTUPINFOW si = { sizeof si };
            PROCESS_INFORMATION pi;
            if (CreateProcessW(NULL, command, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, folder,
                               &si, &pi)) {
                DWORD code = 1;
                WaitForSingleObject(pi.hProcess, INFINITE);
                GetExitCodeProcess(pi.hProcess, &code);
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
                applied = code == 0;
            }
        }
        if (!applied) return;   /* the zip stays for the next start, and the manifest with it */
    }
    /* Only now may the update count as installed. If the manifiesto cannot move, the zip and the
       marker stay so the next start applies the same verified zip again. */
    if (!MoveFileExW(nuevo, destino, MOVEFILE_REPLACE_EXISTING)) return;
    DeleteFileW(zip);
    DeleteFileW(marker);
}

/* The arguments after "--play" when the command line's first argument is exactly that, else NULL. argv[0] ends at its
/* Keep the original argument quoting for --play and --self-update. argv[0] ends at its
   closing quote or at the first blank, with no escapes (the CommandLineToArgvW rule for the program name). */
static const wchar_t *arguments(const wchar_t *line)
{
    if (*line == L'"') {
        line++;
        while (*line && *line != L'"') line++;
        if (*line) line++;
    } else {
        while (*line && *line != L' ' && *line != L'\t') line++;
    }
    while (*line == L' ' || *line == L'\t') line++;
    return line;
}

static const wchar_t *after_flag(const wchar_t *line, const wchar_t *flag)
{
    const size_t len = wcslen(flag);
    if (wcsncmp(line, flag, len) != 0 || (line[len] && line[len] != L' ' && line[len] != L'\t')) return NULL;
    line += len;
    while (*line == L' ' || *line == L'\t') line++;
    return line;
}

static int play(const wchar_t *folder, const wchar_t *args)
{
    wchar_t game[PATH_CHARS], exe[PATH_CHARS];
    STARTUPINFOW si = { sizeof si };
    PROCESS_INFORMATION pi;
    DWORD code = 1;
    if (swprintf(game, PATH_CHARS, L"%ls\\game", folder) < 0 ||
        swprintf(exe, PATH_CHARS, L"%ls\\totk.exe", game) < 0 ||
        GetFileAttributesW(exe) == INVALID_FILE_ATTRIBUTES) return 2;
    size_t size = wcslen(exe) + wcslen(args) + 4;
    wchar_t *command = HeapAlloc(GetProcessHeap(), 0, size * sizeof *command);
    if (!command || swprintf(command, size, L"\"%ls\"%ls%ls", exe, *args ? L" " : L"", args) < 0) return 1;
    if (!CreateProcessW(exe, command, NULL, NULL, FALSE, 0, NULL, game, &si, &pi)) return 1;
    CloseHandle(pi.hThread);
    WaitForSingleObject(pi.hProcess, INFINITE);
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    return (int)code;
}

int WINAPI WinMain(HINSTANCE instance, HINSTANCE previous, LPSTR command_line, int show)
{
    wchar_t folder[PATH_CHARS], python[PATH_CHARS];
    DWORD n = GetModuleFileNameW(NULL, folder, PATH_CHARS);
    STARTUPINFOW si = { sizeof si };
    PROCESS_INFORMATION pi;
    (void)instance; (void)previous; (void)command_line; (void)show;
    SetProcessDPIAware();   /* before the message box exists; the call fails harmlessly when a manifest set it */
    if (n == 0 || n >= PATH_CHARS) { fail(); return 1; }
    while (n > 0 && folder[n - 1] != L'\\') n--;
    folder[n > 0 ? n - 1 : 0] = 0;
    apply_staged(folder);
    const wchar_t *args = arguments(GetCommandLineW());
    const wchar_t *game_args = after_flag(args, L"--play");
    if (game_args) return play(folder, game_args);
    if (!after_flag(args, L"--self-update")) args = L"";
    if (swprintf(python, PATH_CHARS, L"%ls\\python\\pythonw.exe", folder) < 0 ||
        GetFileAttributesW(python) == INVALID_FILE_ATTRIBUTES) { fail(); return 1; }
    size_t size = wcslen(python) + wcslen(args) + 32;
    wchar_t *command = HeapAlloc(GetProcessHeap(), 0, size * sizeof *command);
    if (!command || swprintf(command, size, L"\"%ls\" -m installer.gui %ls", python, args) < 0) { fail(); return 1; }
    if (!CreateProcessW(python, command, NULL, NULL, FALSE, 0, NULL, folder, &si, &pi)) { fail(); return 1; }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
}
