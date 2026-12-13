# Drive the 数弈 window from a script: clicks, keys, and a screenshot.
#
#   pwsh -File tools/drive_window.ps1 -ProcessName shuyi -Actions "click:644,486;wait:2500;shot:build/shot.png"
#
# Actions:
#   click:X,Y   left click at window-client coordinates X,Y (the app's own pixels)
#   key:NAME    send WM_KEYDOWN for a virtual key (SPACE, UP, DOWN, DELETE, 1..9)
#   move:X,Y    move the pointer there, no button: what a hover state needs
#   cmd:ID      send WM_COMMAND, the id the menu puts in it
#   wait:MS     sleep
#   shot:PATH   capture the window to PATH
#
# -WindowClass picks which window of the process to talk to: the board by default,
# or a popup it owns ("ShuyiGameWindow", or "#32770" for a message box).
param(
    [string]$ProcessName = "shuyi",
    [string]$WindowClass = "",
    [Parameter(Mandatory = $true)][string]$Actions
)
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Collections.Generic;
using System.Text;
using System.Runtime.InteropServices;
public class Drive {
    [StructLayout(LayoutKind.Sequential)] public struct POINT { public int X, Y; }
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int Left, Top, Right, Bottom; }
    [DllImport("user32.dll")] public static extern bool ScreenToClient(IntPtr h, ref POINT p);
    [DllImport("user32.dll")] public static extern bool ClientToScreen(IntPtr h, ref POINT p);
    [DllImport("user32.dll")] public static extern IntPtr SendMessageW(IntPtr h, uint m, IntPtr w, IntPtr l);
    [DllImport("user32.dll")] public static extern IntPtr GetDlgItem(IntPtr h, int id);
    [DllImport("user32.dll")] public static extern bool PostMessageW(IntPtr h, uint m, IntPtr w, IntPtr l);
    [DllImport("user32.dll")] public static extern IntPtr ChildWindowFromPointEx(IntPtr h, POINT p, uint flags);
    // The control under a client point, so a click on a button reaches the button.
    public static IntPtr ChildAt(IntPtr parent, POINT p) {
        IntPtr child = ChildWindowFromPointEx(parent, p, 0x0001);  // CWP_SKIPINVISIBLE
        return (child == parent) ? IntPtr.Zero : child;
    }
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr dc, uint flags);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32.dll")] public static extern bool GetCursorPos(out POINT p);
    [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
    [DllImport("user32.dll")] public static extern void mouse_event(uint flags, int dx, int dy, uint data, UIntPtr extra);
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int cmd);
    [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr h, IntPtr after, int x, int y, int cx, int cy, uint flags);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetClassNameW(IntPtr h, StringBuilder name, int size);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowTextW(IntPtr h, StringBuilder name, int size);
    public delegate bool EnumProc(IntPtr h, IntPtr l);
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc proc, IntPtr l);
    // Every visible window of the process, in z-order, so the caller can pick.
    public static List<IntPtr> Windows(uint pid) {
        List<IntPtr> found = new List<IntPtr>();
        EnumWindows(delegate(IntPtr h, IntPtr l) {
            uint other = 0;
            GetWindowThreadProcessId(h, out other);
            if (other == pid && IsWindowVisible(h)) found.Add(h);
            return true;
        }, IntPtr.Zero);
        return found;
    }
    // "class | title" for each, so a popup can be identified before driving it.
    public static List<string> Describe(uint pid) {
        List<string> found = new List<string>();
        foreach (IntPtr h in Windows(pid)) {
            var c = new StringBuilder(256); var t = new StringBuilder(256);
            GetClassNameW(h, c, 256); GetWindowTextW(h, t, 256);
            found.Add(c.ToString() + " | " + t.ToString());
        }
        return found;
    }
}
"@
$proc = Get-Process -Name $ProcessName -ErrorAction Stop | Select-Object -First 1
$h = [IntPtr]::Zero
if ($WindowClass -eq "") {
    $h = $proc.MainWindowHandle
} else {
    foreach ($candidate in [Drive]::Windows([uint32]$proc.Id)) {
        $name = New-Object System.Text.StringBuilder 256
        [void][Drive]::GetClassNameW($candidate, $name, 256)
        if ($name.ToString() -eq $WindowClass) { $h = $candidate; break }
    }
}
if ($h -eq [IntPtr]::Zero) { throw "no window for $ProcessName / $WindowClass" }
[void][Drive]::SetForegroundWindow($h)

function Shot([string]$path) {
    $rect = New-Object Drive+RECT
    [void][Drive]::GetWindowRect($h, [ref]$rect)
    $w = $rect.Right - $rect.Left
    $ht = $rect.Bottom - $rect.Top
    $bmp = New-Object System.Drawing.Bitmap $w, $ht
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $dc = $g.GetHdc()
    [void][Drive]::PrintWindow($h, $dc, 2)
    $g.ReleaseHdc($dc)
    $g.Dispose()
    $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
    Write-Output "shot $path"
}

$keys = @{ SPACE = 0x20; UP = 0x26; DOWN = 0x28; DELETE = 0x2E; LEFT = 0x25; RIGHT = 0x27
           RETURN = 0x0D; ESCAPE = 0x1B; TAB = 0x09; COMMA = 0xBC }
for ($i = 0; $i -lt 9; $i++) { $keys["$($i + 1)"] = 0x31 + $i }

foreach ($action in $Actions.Split(';')) {
    if ($action -eq '') { continue }
    $parts = $action.Split(':')
    switch ($parts[0]) {
        'click' {
            $xy = $parts[1].Split(',')
            # Client coordinates: the window proc receives exactly what we send, so
            # there is no screen-origin arithmetic to get wrong.
            $p = New-Object Drive+POINT
            $p.X = [int]$xy[0]
            $p.Y = [int]$xy[1]
            # A point over a child control belongs to that control, exactly as a
            # real click would deliver it.
            $target = $h
            $child = [Drive]::ChildAt($h, $p)
            if ($child -ne [IntPtr]::Zero) {
                # The point is parent-client: go through screen coordinates to get
                # the child's own idea of where the mouse is.
                $screen = New-Object Drive+POINT
                $screen.X = $p.X
                $screen.Y = $p.Y
                [void][Drive]::ClientToScreen($h, [ref]$screen)
                $q = New-Object Drive+POINT
                $q.X = $screen.X
                $q.Y = $screen.Y
                [void][Drive]::ScreenToClient($child, [ref]$q)
                $p = $q
                $target = $child
            }
            $lp = [IntPtr](($p.Y -shl 16) -bor ($p.X -band 0xFFFF))
            [void][Drive]::SendMessageW($target, 0x0201, [IntPtr]1, $lp)   # WM_LBUTTONDOWN
            [void][Drive]::SendMessageW($target, 0x0202, [IntPtr]0, $lp)   # WM_LBUTTONUP
            Write-Output "click $($xy[0]),$($xy[1])"
        }
        'move' {
            $xy = $parts[1].Split(',')
            $p = New-Object Drive+POINT
            $p.X = [int]$xy[0]
            $p.Y = [int]$xy[1]
            # The real pointer has to go there too: the app arms WM_MOUSELEAVE on
            # the first move, and a synthetic message from a pointer that is not
            # over the window is followed by a leave, which drops the hover state
            # before the screenshot.
            if ($null -eq $script:cursorHome) {
                # Not `$home`: that name is a read-only automatic variable.
                $origin = New-Object Drive+POINT
                [void][Drive]::GetCursorPos([ref]$origin)
                $script:cursorHome = $origin
            }
            $screen = New-Object Drive+POINT
            $screen.X = $p.X
            $screen.Y = $p.Y
            [void][Drive]::ClientToScreen($h, [ref]$screen)
            [void][Drive]::SetCursorPos($screen.X, $screen.Y)
            # One real input event as well: the window arms WM_MOUSELEAVE, and a
            # synthetic move from a pointer the system does not consider parked
            # over the window is followed by a leave that drops the hover before
            # the screenshot.  A 1 px nudge is a genuine move, so the leave never
            # comes.
            [void][Drive]::mouse_event(0x0001, 1, 0, 0, [UIntPtr]::Zero)  # MOUSEEVENTF_MOVE
            $lp = [IntPtr](($p.Y -shl 16) -bor ($p.X -band 0xFFFF))
            [void][Drive]::SendMessageW($h, 0x0200, [IntPtr]0, $lp)   # WM_MOUSEMOVE
            $now = New-Object Drive+POINT
            [void][Drive]::GetCursorPos([ref]$now)
            Write-Output "move $($xy[0]),$($xy[1]) -> screen $($screen.X),$($screen.Y) cursor $($now.X),$($now.Y)"
        }
        'key' {
            $vk = $keys[$parts[1].ToUpper()]
            if ($null -eq $vk) { throw "unknown key $($parts[1])" }
            [void][Drive]::SendMessageW($h, 0x0100, [IntPtr]$vk, [IntPtr]0)
            Write-Output "key $($parts[1])"
        }
        # wheel:X,Y,N  the wheel, N notches (positive = away from the user), with
        # the pointer at client X,Y: the wheel message carries screen coordinates.
        'wheel' {
            $xy = $parts[1].Split(',')
            $screen = New-Object Drive+POINT
            $screen.X = [int]$xy[0]
            $screen.Y = [int]$xy[1]
            [void][Drive]::ClientToScreen($h, [ref]$screen)
            $delta = 120
            if ($xy.Count -gt 2) { $delta = 120 * [int]$xy[2] }
            $w = (($delta -band 0xFFFF) -shl 16)
            $lp = [IntPtr](($screen.Y -shl 16) -bor ($screen.X -band 0xFFFF))
            [void][Drive]::SendMessageW($h, 0x020A, [IntPtr]$w, $lp)
            Write-Output "wheel $($xy[0]),$($xy[1]) $delta"
        }
        # A menu command, by the id the menu puts in WM_COMMAND.  Posted, not
        # sent: a command that opens a modal box would otherwise block this
        # script until someone dismisses it.
        'cmd' {
            [void][Drive]::PostMessageW($h, 0x0111, [IntPtr][int]$parts[1], [IntPtr]0)
            Write-Output "cmd $($parts[1])"
        }
        # text:ID:VALUE  put text into the child control with that id (an edit box),
        # so a dialog can be filled without typing at the keyboard.
        'text' {
            $child = [Drive]::GetDlgItem($h, [int]$parts[1])
            if ($child -eq [IntPtr]::Zero) { throw "no control $($parts[1])" }
            $buffer = [System.Runtime.InteropServices.Marshal]::StringToHGlobalUni($parts[2])
            try {
                [void][Drive]::SendMessageW($child, 0x000C, [IntPtr]0, $buffer)  # WM_SETTEXT
            } finally {
                [System.Runtime.InteropServices.Marshal]::FreeHGlobal($buffer)
            }
            Write-Output "text $($parts[1]) = $($parts[2])"
        }
        # select:ID:INDEX  choose an entry in a combo box by index.
        'select' {
            $child = [Drive]::GetDlgItem($h, [int]$parts[1])
            if ($child -eq [IntPtr]::Zero) { throw "no control $($parts[1])" }
            [void][Drive]::SendMessageW($child, 0x014E, [IntPtr][int]$parts[2], [IntPtr]0)  # CB_SETCURSEL
            Write-Output "select $($parts[1]) = $($parts[2])"
        }
        # Bring the window back without taking the focus: PrintWindow needs it to
        # exist on screen, and a capture must not interrupt whoever is working.
        'show' {
            [void][Drive]::ShowWindow($h, 4)   # SW_SHOWNOACTIVATE
            Write-Output "show"
        }
        # Above every other window, which a hover test needs: the app arms
        # WM_MOUSELEAVE, and a pointer that is over some other window is a leave.
        'front' {
            [void][Drive]::SetWindowPos($h, [IntPtr]-1, 0, 0, 0, 0, 0x0001 -bor 0x0002)  # TOPMOST
            Write-Output "front"
        }
        'unfront' {
            [void][Drive]::SetWindowPos($h, [IntPtr]-2, 0, 0, 0, 0, 0x0001 -bor 0x0002)  # NOTOPMOST
            Write-Output "unfront"
        }
        # Maximise, to check the layout at a size the window was not designed for.
        'max' {
            [void][Drive]::ShowWindow($h, 3)   # SW_MAXIMIZE
            Write-Output "max"
        }
        'restore' {
            [void][Drive]::ShowWindow($h, 9)   # SW_RESTORE
            Write-Output "restore"
        }
        # size:W,H  resize the window (not the client), to test the layout.
        'size' {
            $wh = $parts[1].Split(',')
            [void][Drive]::SetWindowPos($h, [IntPtr]::Zero, 0, 0, [int]$wh[0], [int]$wh[1], 0x0002 -bor 0x0004)
            Write-Output "size $($wh[0]),$($wh[1])"
        }
        # What the process has on screen: a popup's class is what -WindowClass takes.
        'list' {
            foreach ($line in [Drive]::Describe([uint32]$proc.Id)) { Write-Output $line }
        }
        # Close the window, as Alt+F4 or the X would.
        'close' {
            [void][Drive]::PostMessageW($h, 0x0010, [IntPtr]0, [IntPtr]0)   # WM_CLOSE
            Write-Output "close"
        }
        'wait' { Start-Sleep -Milliseconds ([int]$parts[1]) }
        'shot' { Shot $parts[1] }
        default { throw "unknown action $action" }
    }
}

# The pointer only had to be over the window for the captures.
if ($null -ne $script:cursorHome) {
    [void][Drive]::SetCursorPos($script:cursorHome.X, $script:cursorHome.Y)
}
