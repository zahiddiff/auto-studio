// AutoStudio.exe: the Auto Studio window. It starts the app's Python server without a console,
// shows it in its own window (Microsoft WebView2) and stops it when the window is closed.
// Built by packaging/build_installer.py with the C# compiler that comes with Windows (C# 5).
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

static class Program
{
    [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr h, int cmd);
    [DllImport("user32.dll")] static extern bool IsIconic(IntPtr h);
    [DllImport("shell32.dll", CharSet = CharSet.Unicode)] static extern int SetCurrentProcessExplicitAppUserModelID(string id);

    [STAThread]
    static void Main()
    {
        SetCurrentProcessExplicitAppUserModelID("zahiddiff.AutoStudio");
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        bool first;
        string key = Application.StartupPath.ToLowerInvariant().Replace('\\', '/');
        using (new Mutex(true, "AutoStudio:" + key, out first))
        {
            if (first) Application.Run(new MainWindow());
            else ShowRunning();
        }
    }

    static void ShowRunning()
    {
        foreach (Process p in Process.GetProcessesByName(Process.GetCurrentProcess().ProcessName))
        {
            if (p.Id == Process.GetCurrentProcess().Id || p.MainWindowHandle == IntPtr.Zero) continue;
            if (IsIconic(p.MainWindowHandle)) ShowWindow(p.MainWindowHandle, 9);
            SetForegroundWindow(p.MainWindowHandle);
            return;
        }
    }
}

class MainWindow : Form
{
    static readonly Color Back = Color.FromArgb(15, 17, 21);
    readonly string home = Application.StartupPath;
    readonly string data;
    readonly WebView2 web = new WebView2();
    readonly Label splash = new Label();
    readonly KillOnClose job = new KillOnClose();
    readonly object logLock = new object();
    readonly Queue<string> tail = new Queue<string>();
    StreamWriter log;
    Process server;
    string url = "";
    bool closing;

    [DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr h, int attr, ref int value, int size);

    public MainWindow()
    {
        string d = Environment.GetEnvironmentVariable("AUTOSTUDIO_DATA");
        data = string.IsNullOrEmpty(d) ? Path.Combine(home, "data") : d;
        Text = "Auto Studio";
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        BackColor = Back;
        AutoScaleMode = AutoScaleMode.Dpi;
        StartPosition = FormStartPosition.CenterScreen;
        Rectangle area = Screen.PrimaryScreen.WorkingArea;
        float k = DeviceDpi / 96f;
        Size = new Size(Math.Min((int)(1440 * k), area.Width * 94 / 100), Math.Min((int)(920 * k), area.Height * 94 / 100));
        MinimumSize = new Size((int)(760 * k), (int)(520 * k));
        splash.Dock = DockStyle.Fill;
        splash.ForeColor = Color.FromArgb(200, 205, 215);
        splash.Font = new Font("Segoe UI", 13f);
        splash.TextAlign = ContentAlignment.MiddleCenter;
        splash.Text = "Starting Auto Studio…";
        web.Dock = DockStyle.Fill;
        web.DefaultBackgroundColor = Back;
        web.Visible = false;
        Controls.Add(splash);
        Controls.Add(web);
        Load += async delegate { await Begin(); };
        FormClosing += OnClosingWindow;
    }

    protected override void OnHandleCreated(EventArgs e)
    {
        base.OnHandleCreated(e);
        int on = 1;
        DwmSetWindowAttribute(Handle, 20, ref on, 4);   // dark title bar
    }

    async Task Begin()
    {
        try
        {
            CoreWebView2Environment env = await CoreWebView2Environment.CreateAsync(null, Path.Combine(home, "webview"), null);
            await web.EnsureCoreWebView2Async(env);
        }
        catch (Exception e)
        {
            splash.Text = "Auto Studio needs the Microsoft WebView2 Runtime.\nRun the Auto Studio installer again to add it.\n\n" + e.Message;
            return;
        }
        CoreWebView2 w = web.CoreWebView2;
        w.Settings.AreDevToolsEnabled = false;
        w.Settings.IsStatusBarEnabled = false;
        w.Settings.AreBrowserAcceleratorKeysEnabled = false;
        w.ContextMenuRequested += delegate(object s, CoreWebView2ContextMenuRequestedEventArgs a) { if (!a.ContextMenuTarget.IsEditable) a.Handled = true; };
        w.NewWindowRequested += delegate(object s, CoreWebView2NewWindowRequestedEventArgs a) { a.Handled = true; OpenOutside(a.Uri); };
        w.NavigationStarting += delegate(object s, CoreWebView2NavigationStartingEventArgs a)
        {
            if (a.Uri.StartsWith("data:") || a.Uri.StartsWith("about:") || (url != "" && a.Uri.StartsWith(url))) return;
            a.Cancel = true;
            OpenOutside(a.Uri);
        };
        w.WebMessageReceived += OnMessage;
        await StartServer();
    }

    static void OpenOutside(string uri)
    {
        if (uri.StartsWith("https://") || uri.StartsWith("http://")) Process.Start(uri);
    }

    // ------------------------------------------------------------ the server

    async Task StartServer()
    {
        splash.Text = "Starting Auto Studio…";
        splash.Visible = true;
        web.Visible = false;
        string python = Path.Combine(home, "python", "python.exe");
        if (!File.Exists(python))
        {
            splash.Text = "Some files of Auto Studio are missing.\nRun the Auto Studio installer again.";
            return;
        }
        Directory.CreateDirectory(data);
        OpenLog();
        int port = FreePort();
        url = "http://127.0.0.1:" + port + "/";
        ProcessStartInfo i = new ProcessStartInfo(python, "-X faulthandler -m autostudio --no-browser --port " + port);
        i.WorkingDirectory = home;
        i.UseShellExecute = false;
        i.CreateNoWindow = true;
        i.RedirectStandardOutput = true;
        i.RedirectStandardError = true;
        i.StandardOutputEncoding = Encoding.UTF8;
        i.StandardErrorEncoding = Encoding.UTF8;
        i.EnvironmentVariables["AUTOSTUDIO_DATA"] = data;
        i.EnvironmentVariables["PYTHONUTF8"] = "1";
        i.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
        Process p = new Process();
        p.StartInfo = i;
        p.EnableRaisingEvents = true;
        p.OutputDataReceived += delegate(object s, DataReceivedEventArgs a) { Log(a.Data); };
        p.ErrorDataReceived += delegate(object s, DataReceivedEventArgs a) { Log(a.Data); };
        p.Exited += delegate { if (!closing && IsHandleCreated) BeginInvoke((Action)delegate { if (server == p) ShowStopped(p); }); };
        server = p;
        try { p.Start(); }
        catch (Exception e) { splash.Text = "Auto Studio could not start.\n\n" + e.Message; return; }
        job.Add(p);
        p.BeginOutputReadLine();
        p.BeginErrorReadLine();
        for (int n = 0; !p.HasExited && !closing; n++)
        {
            if (await Get("api/info", 3000) != null)
            {
                web.CoreWebView2.Navigate(url);
                web.Visible = true;
                splash.Visible = false;
                return;
            }
            if (n == 60) splash.Text = "Starting Auto Studio…\nThis is taking longer than usual.";
            await Task.Delay(250);
        }
    }

    static int FreePort()
    {
        for (int port = 7865; port < 7915; port++)
        {
            TcpListener l = new TcpListener(IPAddress.Loopback, port);
            l.ExclusiveAddressUse = true;
            try { l.Start(); l.Stop(); return port; }
            catch (SocketException) { }
        }
        return 7865;
    }

    Task<string> Get(string path, int timeout)
    {
        string address = url + path;
        return Task.Run(delegate
        {
            try
            {
                HttpWebRequest r = (HttpWebRequest)WebRequest.Create(address);
                r.Timeout = timeout;
                r.Proxy = null;
                using (WebResponse a = r.GetResponse())
                using (StreamReader t = new StreamReader(a.GetResponseStream())) return t.ReadToEnd();
            }
            catch (Exception) { return null; }
        });
    }

    void ShowStopped(Process p)
    {
        p.WaitForExit(2000);
        string lines;
        lock (logLock) lines = string.Join("\n", tail.ToArray());
        string html = "<!doctype html><meta charset=utf-8><style>body{background:#0f1115;color:#e8eaef;font:15px/1.5 'Segoe UI';margin:0;padding:48px;color-scheme:dark}"
            + "pre{background:#171a21;border:1px solid #2a2f3a;border-radius:10px;padding:14px;white-space:pre-wrap;font-size:12px;max-height:50vh;overflow:auto}"
            + "button{background:#e23744;color:#fff;border:0;border-radius:8px;padding:10px 18px;font:inherit;cursor:pointer}</style>"
            + "<h2>Auto Studio stopped working</h2><p>Your photos and finished pictures are saved. Press the button to start it again.</p>"
            + "<button onclick=\"chrome.webview.postMessage('restart')\">Start again</button>"
            + "<p style='color:#8b93a3'>What happened (code " + p.ExitCode + "; the full text is in " + WebUtility.HtmlEncode(Path.Combine(data, "log.txt")) + "):</p><pre>"
            + WebUtility.HtmlEncode(lines) + "</pre>";
        web.CoreWebView2.NavigateToString(html);
        web.Visible = true;
        splash.Visible = false;
    }

    // ------------------------------------------------------------ log

    void OpenLog()
    {
        lock (logLock)
        {
            tail.Clear();
            if (log != null) return;   // started again in the same window: keep writing
            string f = Path.Combine(data, "log.txt"), old = Path.Combine(data, "log-previous.txt");
            try
            {
                if (File.Exists(f)) { File.Delete(old); File.Move(f, old); }
                log = new StreamWriter(f, false, new UTF8Encoding(false));
                log.AutoFlush = true;
            }
            catch (IOException) { }
        }
    }

    void Log(string line)
    {
        if (string.IsNullOrEmpty(line)) return;
        lock (logLock)
        {
            tail.Enqueue(line);
            while (tail.Count > 40) tail.Dequeue();
            if (log != null) try { log.WriteLine(DateTime.Now.ToString("HH:mm:ss ") + line); } catch (IOException) { }
        }
    }

    // ------------------------------------------------------------ messages from the page, closing

    async void OnMessage(object sender, CoreWebView2WebMessageReceivedEventArgs a)
    {
        string m;
        try { m = a.TryGetWebMessageAsString(); } catch (ArgumentException) { return; }
        if (m == "restart" && (server == null || server.HasExited)) await StartServer();
        if (m == "pick-folder")
        {
            using (FolderBrowserDialog d = new FolderBrowserDialog())
            {
                d.Description = "Choose the folder with your car photos (sub-folders are included)";
                d.ShowNewFolderButton = false;
                if (d.ShowDialog(this) == DialogResult.OK)
                    web.CoreWebView2.PostWebMessageAsJson("{\"folder\":\"" + d.SelectedPath.Replace("\\", "\\\\") + "\"}");
            }
        }
    }

    void OnClosingWindow(object sender, FormClosingEventArgs e)
    {
        if (e.CloseReason == CloseReason.UserClosing && server != null && !server.HasExited)
        {
            string items = Get("api/items", 2000).Result ?? "";
            if (Regex.IsMatch(items, "\"pending_jobs\":\\s*[1-9]") || Regex.IsMatch(items, "\"current\":\\s*\\{\\s*\""))
            {
                DialogResult r = MessageBox.Show(this, "Auto Studio is still working on your pictures.\nThe rest will be made the next time you open it.\n\nClose it now?",
                    "Auto Studio", MessageBoxButtons.YesNo, MessageBoxIcon.Question, MessageBoxDefaultButton.Button2);
                if (r != DialogResult.Yes) { e.Cancel = true; return; }
            }
        }
        closing = true;
        job.Dispose();   // ends the server and anything it started
    }
}

// A Windows job object: when it is closed, or this program ends in any way, Windows ends the server too.
class KillOnClose : IDisposable
{
    [StructLayout(LayoutKind.Sequential)]
    struct Limits
    {
        public long a, b; public uint Flags; public UIntPtr c, d; public uint e; public UIntPtr f; public uint g, h;
        public ulong i1, i2, i3, i4, i5, i6; public UIntPtr j, k, l, m;
    }
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr CreateJobObject(IntPtr sec, string name);
    [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr job, int cls, ref Limits info, int size);
    [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
    IntPtr handle = CreateJobObject(IntPtr.Zero, null);

    public KillOnClose()
    {
        Limits l = new Limits();
        l.Flags = 0x2000;   // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        SetInformationJobObject(handle, 9, ref l, Marshal.SizeOf(typeof(Limits)));
    }
    public void Add(Process p) { AssignProcessToJobObject(handle, p.Handle); }
    public void Dispose() { if (handle != IntPtr.Zero) CloseHandle(handle); handle = IntPtr.Zero; }
}
