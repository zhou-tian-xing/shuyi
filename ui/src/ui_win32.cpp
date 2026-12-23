// 数弈 — native Win32/GDI user interface.  No web view, browser, or HTML.
//
// The window is one board and three pieces of chrome:
//
//   menu         文件 / 对局 / 规则 / 引擎 / 帮助 — everything that is not a move;
//   left         what the analysis produced: the verdict, the move list, the
//                score, and the curves of the line on screen;
//   right        the record tree: every move ever played from this game, with a
//                branch per alternative, so going back is navigation, not undo;
//   bottom       the A value and the pieces still in hand, small.
//
// Outside a game the window never moves for you.  It is a review surface: both
// sides are yours to place, and the engine only answers to Space.  A game is
// started from the 对局 menu; while one runs the left panel is not drawn and the
// per-move colours are off, because the engine's own numbers would be advice.
// The numbers are still collected in memory -- the engine's move and the
// position it leads to come out of one search -- so the analysis is all there
// the moment the game ends.
//
// Everything else lives in the menu bar (five items) or in the help window.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <windowsx.h>
#include <commctrl.h>
#include <commdlg.h>
#include <imm.h>
#include <shellapi.h>

#include "discovery.h"
#include "engine_client.h"
#include "engine_view.h"
#include "game_record.h"
#include "shuyi/format.h"
#include "shuyi/io.h"
#include "shuyi/position.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace shuyi;

namespace {

// ---------------------------------------------------------------------------
// Command ids
// ---------------------------------------------------------------------------
constexpr int ID_NEW_GAME = 1001;
constexpr int ID_SAVE_RECORD = 1002;
constexpr int ID_LOAD_RECORD = 1003;
constexpr int ID_EXIT = 1004;

// 对局: the only place where a computer ever moves.
constexpr int ID_GAME_NEW = 2001;
constexpr int ID_GAME_RESIGN = 2002;
constexpr int ID_GAME_END = 2003;
constexpr int ID_GAME_START = 2004;     // the new-game dialog: 开始
constexpr int ID_GAME_CANCEL = 2005;    // the new-game dialog: 取消
constexpr int ID_GAME_FROM_HERE = 2006; // "start from the position on screen"
constexpr int ID_GAME_HUMAN_RED = 2007;
constexpr int ID_GAME_HUMAN_BLACK = 2008;
constexpr int ID_GAME_ENGINE = 2009; // the engine-kind combo box
constexpr int ID_GAME_VISITS = 2010; // the per-move budget edit box
constexpr int ID_GAME_NEW_AI = 2011; // the AI-vs-AI dialog
constexpr int ID_GAME_UNIT = 2012;   // what that number counts: seconds or visits
// How the engine plays its side: an analysis the window plays from, or a bare
// genmove that leaves no numbers behind.
constexpr int ID_GAME_MODE_ANALYSIS = 2013;
constexpr int ID_GAME_MODE_GENMOVE = 2014;

// The AI-vs-AI dialog's controls: one row per side, then the mode.
constexpr int ID_AI_START = 2111;
constexpr int ID_AI_CANCEL = 2112;
constexpr int ID_AI_RED_ENGINE = 2113;
constexpr int ID_AI_BLACK_ENGINE = 2114;
constexpr int ID_AI_RED_BUDGET = 2115;
constexpr int ID_AI_BLACK_BUDGET = 2116;
constexpr int ID_AI_RED_UNIT = 2117;
constexpr int ID_AI_BLACK_UNIT = 2118;
constexpr int ID_AI_MODE_ANALYSIS = 2119;
constexpr int ID_AI_MODE_GENMOVE = 2120;
constexpr int ID_AI_FROM_HERE = 2121;

// 自动分析 dialog.
constexpr int ID_AUTO_FROM = 2211;
constexpr int ID_AUTO_TO = 2212;
constexpr int ID_AUTO_UNIT = 2213;
constexpr int ID_AUTO_VALUE = 2214;
constexpr int ID_AUTO_START = 2215;
constexpr int ID_AUTO_CANCEL = 2216;
constexpr int ID_AUTO_ANALYSIS = 5221; // 分析 → 自动分析…
constexpr int ID_OWNERSHIP_OFF = 5222;       // 分析 → 不显示 ownership
constexpr int ID_OWNERSHIP_CURRENT = 5223;   // 分析 → 显示当前 ownership
constexpr int ID_OWNERSHIP_PREDICTED = 5224; // 分析 → 显示预测 ownership

constexpr int ID_A_PLUS = 3001;
constexpr int ID_A_MINUS = 3002;

constexpr int ID_GUIDE = 4001;
constexpr int ID_PROJECT_PAGE = 4002;
constexpr int ID_ABOUT = 4003;

constexpr int ID_RULESET_CLASSIC = 5101;
constexpr int ID_RULESET_BLOCKING = 5102;
constexpr int ID_RULESET_NOPASS = 5103;
constexpr int ID_ENGINE_OFF = 5001;
constexpr int ID_ENGINE_MCTS = 5003;
constexpr int ID_ENGINE_MCTS_NN = 5004;  // popup: one entry per model file
constexpr int ID_ENGINE_PICK = 5007;
constexpr int ID_ENGINE_AUTO = 5008;
constexpr int ID_ENGINE_INFO = 5009;
constexpr int ID_SETTINGS = 5010;
constexpr int ID_PROB_V0 = 5201;
constexpr int ID_PROB_V4 = 5202;
constexpr int ID_PROB_V4E = 5203;
constexpr int ID_PROB_V5 = 5204;
constexpr int ID_MODEL_RESCAN = 6090;
constexpr int ID_MODEL_BASE = 6100;  // + model index
constexpr int ID_MODEL_LIMIT = 6400; // exclusive upper bound, below nothing else
constexpr int ID_SETTINGS_OK = 6001;
constexpr int ID_SETTINGS_CANCEL = 6002;

constexpr const wchar_t* kProjectUrl = L"https://github.com/zhou-tian-xing/shuyi";

// Simulations per analysis and per move are settings (default 512).  A visit
// budget is the only machine-independent unit: 512 visits is 512 visits on the
// laptop and on the GPU, so two runs of the same position are comparable.
constexpr int kDefaultVisits = 512;
// A budget counted in time is entered in whole seconds per move.
constexpr int kMaxTimeSec = 3600;
constexpr const wchar_t* kSettingsClass = L"ShuyiSettingsWindow";
constexpr const wchar_t* kGameClass = L"ShuyiGameWindow";
constexpr const wchar_t* kAiGameClass = L"ShuyiAiGameWindow";
constexpr const wchar_t* kAutoClass = L"ShuyiAutoAnalysisWindow";

constexpr UINT WM_APP_RESET = WM_APP + 1;

// A game against the engine.  Outside one the window is a review surface: both
// sides are placed by the user, and the engine only answers when asked.
enum class GamePhase { Review, Playing, Finished };
enum class GameEnd { Stones, Resign, Abandon };
enum class EngineChoice { Off, Mcts, MctsNn, Prob };
// The traditional engine's evaluation modes.  V0 is the original
// P + 0.55H + A, V4 adds the strict formation term, V4-E tapers it early.
// The names are the engine's own; the window only relays them.
enum class ProbMode { V0, V4, V4E, V5 };
// A game is either against the engine or between two engines.  The difference is
// not cosmetic: with nobody at the board the search's numbers are not advice, so
// they stay on screen, and the moves come from two separate engine processes.
enum class GameKind { HumanVsAi, AiVsAi };
// What the number in a side's budget box counts.
enum class SideBudget { Visits, TimeMs };

// One machine player.  In an AI-vs-AI game each side has one of these; a spread
// over both sides is what lets the two processes differ in engine, model, and how
// much they may think.
struct SidePlan {
    EngineChoice choice = EngineChoice::MctsNn;
    std::string model;                 // .bin / .onnx path, empty for plain MCTS
    ProbMode probMode = ProbMode::V5;  // used only when choice is Prob
    int visits = kDefaultVisits;
    int timeMs = 1000;
    SideBudget budget = SideBudget::Visits;
};

struct GameSession {
    GamePhase phase = GamePhase::Review;
    GameKind kind = GameKind::HumanVsAi;
    Player human = Player::Red;        // the side the user plays; unused in an AI game
    int visits = kDefaultVisits;       // the engine's budget for one move, in visits
    SideBudget budget = SideBudget::Visits;
    int timeMs = 1000;                 // the same budget when it is counted in time
    // AI vs AI: the two machine sides and how their numbers are produced.
    SidePlan red;
    SidePlan black;
    bool analysisMode = true;          // AI games: publish analyse numbers, or just genmove
    std::wstring stamp;                // local start time, for the record's name
    Outcome result = Outcome::Ongoing; // the verdict once finished
    std::wstring note;                 // "认输" / "结束对局", empty when the stones ran out
    int finalNode = -1;                // the node the game ended on
};
GameSession g_game;

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
HWND g_hwnd = nullptr;
HMENU g_menu = nullptr;
HMENU g_gameMenu = nullptr;
HMENU g_analyseMenu = nullptr;
HMENU g_rulesetMenu = nullptr;
HMENU g_engineMenu = nullptr;
HMENU g_modelMenu = nullptr;
int g_modelMenuPosition = -1;
HMENU g_probMenu = nullptr;
int g_probMenuPosition = -1;

struct ModelEntry {
    // Win32 *A functions speak the ANSI code page, so paths found by scanning are
    // ANSI; the engine re-parses its command line as UTF-8.  Keep both.
    std::string path;        // ANSI, for Win32 / fopen
    std::string enginePath;  // UTF-8, what set_model receives
    std::wstring label;      // "run-name/file.bin", unique in the menu
    int ruleset = 0;         // 0 classic, 1 blocking, -1 unknown
    int steps = 0;           // training steps from "-s<steps>-", 0 when unknown
    bool onnx = false;       // .onnx model for numerith_onnx_engine.exe
};
std::vector<ModelEntry> g_modelList;
std::string g_nnModelPath;
// The engine is a separate program.  Its path is a user setting (shuyi-ui.ini).
std::wstring g_enginePath;
std::wstring g_enginePathUsed;
bool g_engineAuto = true;
HINSTANCE g_instance = nullptr;

// The record owns the game; the position is always "the node on screen".
GameRecord g_record;
Position g_position;
// Which record node the running analysis belongs to (-1: none).  The analysis is
// cached *on that node*, so navigating away and back shows the same numbers.
int g_analysisNode = -1;
// Which analysis run `g_analysisNode` belongs to.  One run is one search tree:
// it starts when the tree does and lives until the engine's board is rebuilt
// (`clear_board`, a new position, a new process).  Visits are only comparable
// inside a run, so nothing may be refused across two of them.
int g_analysisRun = 0;
// The command id of the `analyze` whose `info` lines belong to `g_analysisNode`.
// A line from an earlier search must never be filed under the position on screen:
// it is a number about another position, and it would show up as a wrong one.
std::string g_analysisId;
// Whether the command in `g_analysisId` is a snapshot request: an analysis whose
// budget the tree has already spent, sent only to publish what the engine knows
// about the position a move led to.  It does not search, and it must not turn a
// pause into a finished run.
bool g_snapshot = false;
// How fast the running search is spending visits, measured between two snapshots
// of the same command.  A paused search keeps its tree, so a resumed one reports
// the visits it spent *before* the pause; dividing that by the time this search
// has run is how the panel once showed a search doing 40k visits a second.
std::string g_rateCommand;
double g_rateVisits = 0.0;
long long g_rateMs = 0;
double g_rate = 0.0;
// Whether the record in memory differs from the last file it was read from or
// written to.  Everything that throws the record away asks first when it is set.
bool g_recordDirty = false;

constexpr double kDefaultAValue = 0.5;
constexpr double kAValueStep = 0.5;
double g_aValue = kDefaultAValue;
int g_selected = 1;
int g_hoverCell = -1;
bool g_thinking = false;
int g_dpi = 96;
int g_treeScroll = 0;
// Where the chart was drawn last.  A click on it is a jump to that move, and the
// hit test has to use the same pixels the curves do -- the panel's content above
// the chart decides where it starts, so the two cannot be computed twice.
RECT g_chartOnScreen{};

EngineClient g_engineClient;
EngineChoice g_engineChoice = EngineChoice::Off;
ProbMode g_probMode = ProbMode::V5;
// The running engine advertises `display=search`: it is a depth-first search that
// publishes best move, PV, nodes, depth and score, not an MCTS tree.  The window
// then draws those numbers only -- no win rate, no margin, no candidate list and
// no trend chart -- because there is nothing behind those fields to draw.
bool g_engineSearchOnly = false;

// An AI-vs-AI game runs two engine processes, one per side, so the two models and
// their trees never share a street.  They exist only for the length of the game:
// the review engine above is stopped when one starts and restarted when it ends,
// which keeps the window at two engines instead of three.
struct AiEngine {
    EngineClient client;
    EngineChoice choice = EngineChoice::Off;
    std::string model;
    ProbMode probMode = ProbMode::V5;
    std::wstring path;
    bool ready = false;
    bool searchOnly = false;
};
AiEngine g_ai[2];  // [0] red, [1] black
// Which engine the search in flight belongs to: 0 the review engine above, 1 and 2
// the two AI sides.  Every engine line is filed against it, so a late reply from
// the side that just moved cannot be mistaken for the side that is thinking now.
int g_searchSlot = 0;
// A time budget only exists in a search the engine stops by itself (genmove); an
// analysis with no visit limit has to be stopped from here, so the deadline and
// the stop it sent are tracked.
DWORD g_gameDeadline = 0;
bool g_gameStopPending = false;

// 自动分析: one search per position on the main line, in order.  The run is a
// sequencer, not a mode: it starts a search, waits for it to end, and moves one
// ply on.  Every user action ends it (a click, a key, a menu item), and it never
// survives a navigation the user made.
enum class AutoBudget {
    Visits,    // a visit budget per point
    TimeMs,    // a clock the window enforces (analyze has none)
    TopVisits, // until the first candidate holds this many visits
};
struct AutoRun {
    bool active = false;
    AutoBudget budget = AutoBudget::Visits;
    int visits = 0;
    int timeMs = 0;
    int topVisits = 0;
    std::vector<int> nodes;
    std::size_t next = 0;
    DWORD deadline = 0;
    bool stopPending = false;
};
AutoRun g_auto;

bool g_analysisOn = false;
bool g_analysisFinished = false;
// A stop was sent and its final `info` has not arrived yet.  The search is no
// longer "on" (another Space may start a new one), but the engine's last numbers
// are exactly what the user stopped for, so they must still be accepted.
bool g_analysisStopping = false;
// A search whose numbers are being stored but not shown: the position the user
// is thinking about during a game.  It is the engine's own tree continued, so it
// costs the game nothing but the idle time -- and it is why the finished game has
// an analysis at all.
bool g_silentAnalysis = false;
int g_analysisVisits = kDefaultVisits;
int g_playVisits = kDefaultVisits;
bool g_enginePending = false;
std::string g_pendingReplyId;
int g_commandId = 0;
std::wstring g_engineMessage = L"引擎未启用";
// The last line sent to the engine.  A rejection names it, because "wrong side to
// move" with no command attached is a sentence about nothing the user can see.
std::string g_lastEngineCommand;
// A rejection carries the id of the command that earned it, and by the time the
// answer is read the window may have sent a dozen newer ones (a wheel scroll sends
// stop, clear_board, fifty plays and analyze per notch).  Naming the last command
// then blamed an analyze for what a play said.  Kept small: ids are read once.
std::map<std::string, std::string> g_commandLabels;
bool g_engineReady = false;
// Whether this binary advertises `report`: publishing the tree it still holds for
// the position on the board without searching.  Without it the window simply does
// not ask -- stepping through a record then shows only the analyses the record
// already has, which is the honest answer.
bool g_engineReports = false;
// Whether the engine in use can publish per-cell ownership at all: the command
// exists (capabilities carries the key) and the loaded model has the 3-class
// head (the value is 1).  Decided when the engine starts, not guessed.
bool g_engineOwnership = false;
// What the board shows of who owns each cell.  `Current` is the control the
// position scores right now, which the board itself answers and no engine is
// involved in; `Predicted` is the network's forecast of the final one, which
// costs a forward pass and only a model with the 3-class head can give.
enum class OwnershipMode { Off, Current, Predicted };
OwnershipMode g_ownership = OwnershipMode::Off;
// The predicted map of the position after a hovered mark's move: what the board
// would say if that move were played.  The engine publishes it for the move the
// pointer is on with every analysis it streams, and the window caches it by cell
// for the position on screen.  Pointing at a cell reads whatever map the cache
// already holds for it; the engine's next streamed snapshot replaces it in place.
std::map<int, std::array<float, kCells>> g_hoverOwnershipMaps;
std::uint64_t g_hoverOwnershipMapsKey = 0;
// The move the engine has been told about (`set_hover`), so a reply for a cell the
// pointer has left is not sent again and a move that has not changed is not either.
Move g_hoverAsked{};
std::uint64_t g_hoverAskedKey = 0;
// An idle engine publishes nothing by itself.  A `report` requested for the hovered
// mark's ownership map is matched by this id; its `info` updates the cache when it
// lands, and nothing in the window waits for it.
std::string g_hoverReportId;
// The window's own frame clock.  Repainting runs on this, never on the engine's
// reporting interval: a stream update only changes what the next frame draws.
constexpr UINT_PTR kFrameTimer = 1;
constexpr UINT kFrameMs = 16;
Ruleset g_ruleset = kDefaultRuleset;
// A record given on the command line is loaded once the window exists.  Loading it
// before the message loop runs would be undone by the queued reset.
std::wstring g_pendingOpen;

HFONT g_fontTitle = nullptr;
HFONT g_fontSubtitle = nullptr;
HFONT g_fontTurn = nullptr;
HFONT g_fontBig = nullptr;
HFONT g_fontPiece = nullptr;
HFONT g_fontUi = nullptr;
HFONT g_fontSmall = nullptr;
HFONT g_fontCoord = nullptr;
HFONT g_fontTiny = nullptr;  // the superscript piece count

const COLORREF kBackground = RGB(22, 26, 33);
const COLORREF kPanel = RGB(36, 41, 50);
const COLORREF kPanelSoft = RGB(45, 51, 62);
const COLORREF kPanelDeep = RGB(29, 33, 41);
const COLORREF kBoard = RGB(225, 201, 153);
const COLORREF kBoardLine = RGB(105, 77, 44);
const COLORREF kText = RGB(238, 233, 224);
const COLORREF kMuted = RGB(166, 170, 178);
const COLORREF kGold = RGB(229, 184, 94);
const COLORREF kRed = RGB(191, 52, 52);
const COLORREF kRedSoft = RGB(224, 139, 125);
const COLORREF kBlack = RGB(32, 35, 42);
const COLORREF kBlackSoft = RGB(128, 133, 144);
const COLORREF kGreen = RGB(105, 188, 133);
const COLORREF kCyan = RGB(100, 198, 244);
// The one bright colour in the window: it labels a preview, which is not part of
// the position and must not be mistaken for one.
const COLORREF kPreviewYellow = RGB(255, 214, 64);

int queryDpi() {
    HDC screen = GetDC(nullptr);
    int dpi = screen ? GetDeviceCaps(screen, LOGPIXELSY) : 96;
    if (screen) ReleaseDC(nullptr, screen);
    return dpi > 0 ? dpi : 96;
}

int scale(int value) { return MulDiv(value, g_dpi, 96); }

COLORREF mixColor(COLORREF a, COLORREF b, double t) {
    t = std::clamp(t, 0.0, 1.0);
    const auto mix = [&](int x, int y) {
        return static_cast<int>(std::lround(x * (1.0 - t) + y * t));
    };
    return RGB(mix(GetRValue(a), GetRValue(b)), mix(GetGValue(a), GetGValue(b)),
               mix(GetBValue(a), GetBValue(b)));
}

void refresh(bool immediate = false);
void maybeAiMove();
void aiGameStep();
void stopEngineProcess();
void setAValue(double value);
void syncEngineChecks();
void syncEnginePosition();
bool aiGameRunning();
void openSettings();
void goToNode(int id, bool fromAuto = false);
int treeScrollFor(int id);
void sendEngineStopIfRunning();
bool sendEngine(const std::string& line);
void startEngineAnalysis();
void startSilentAnalysis();
void requestAnalysisSnapshot();
void setOwnershipMode(OwnershipMode mode);
void syncOwnershipMenu();
void pumpHoverOwnership();
void noteHoverOwnership(const EngineAnalysisView& view);
const CellAnalysisView* hoveredMark();
void playAnalysisChoice();
void humanGamePlayBest();
void autoAnalysisStep();
void autoAnalysisAdvance();
void stopAutoAnalysis();
bool searchDisplay();
int textWidth(HDC dc, const std::wstring& text, HFONT font);
const char* probModeName(ProbMode mode);

void endGame(GameEnd reason, bool notify = true);
void syncGameMenu();
bool confirmDiscard();
bool saveRecordToFile();
bool loadRecordFromPath(const std::wstring& path);
bool loadRecordFromText(const std::string& text);

// ---------------------------------------------------------------------------
// Small GDI helpers
// ---------------------------------------------------------------------------
void fillRectColor(HDC dc, const RECT& rect, COLORREF color) {
    HBRUSH brush = CreateSolidBrush(color);
    FillRect(dc, &rect, brush);
    DeleteObject(brush);
}

void roundRect(HDC dc, const RECT& rect, int radius, COLORREF fill, COLORREF border = CLR_INVALID,
               int borderWidth = 1) {
    HBRUSH brush = CreateSolidBrush(fill);
    HPEN pen = border == CLR_INVALID ? CreatePen(PS_NULL, 0, fill)
                                     : CreatePen(PS_SOLID, borderWidth, border);
    HGDIOBJ oldBrush = SelectObject(dc, brush);
    HGDIOBJ oldPen = SelectObject(dc, pen);
    RoundRect(dc, rect.left, rect.top, rect.right, rect.bottom, radius, radius);
    SelectObject(dc, oldPen);
    SelectObject(dc, oldBrush);
    DeleteObject(pen);
    DeleteObject(brush);
}

void line(HDC dc, int x1, int y1, int x2, int y2, COLORREF color, int width = 1,
          bool dashed = false) {
    HPEN pen = CreatePen(dashed ? PS_DASH : PS_SOLID, width, color);
    HGDIOBJ old = SelectObject(dc, pen);
    MoveToEx(dc, x1, y1, nullptr);
    LineTo(dc, x2, y2);
    SelectObject(dc, old);
    DeleteObject(pen);
}

void drawTextRect(HDC dc, const std::wstring& text, RECT rect, HFONT font, COLORREF color,
                  UINT flags = DT_CENTER | DT_VCENTER | DT_SINGLELINE) {
    HGDIOBJ oldFont = SelectObject(dc, font);
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, color);
    DrawTextW(dc, text.c_str(), -1, &rect, flags | DT_NOPREFIX);
    SelectObject(dc, oldFont);
}

void drawTextAt(HDC dc, const std::wstring& text, int x, int y, int width, int height, HFONT font,
                COLORREF color, UINT flags = DT_CENTER | DT_VCENTER | DT_SINGLELINE) {
    RECT rect{x, y, x + width, y + height};
    drawTextRect(dc, text, rect, font, color, flags);
}

void filledCircle(HDC dc, int cx, int cy, int radius, COLORREF fill, COLORREF border = CLR_INVALID,
                  int borderWidth = 1) {
    HBRUSH brush = CreateSolidBrush(fill);
    HPEN pen = border == CLR_INVALID ? CreatePen(PS_NULL, 0, fill)
                                     : CreatePen(PS_SOLID, borderWidth, border);
    HGDIOBJ oldBrush = SelectObject(dc, brush);
    HGDIOBJ oldPen = SelectObject(dc, pen);
    Ellipse(dc, cx - radius, cy - radius, cx + radius, cy + radius);
    SelectObject(dc, oldPen);
    SelectObject(dc, oldBrush);
    DeleteObject(pen);
    DeleteObject(brush);
}

// A rounded-square outline only: the shape of a stone, none of its fill, so what is
// underneath (an analysis mark, the board) stays readable.
void outlineRound(HDC dc, int cx, int cy, int radius, int width, COLORREF colour) {
    const RECT box{cx - radius, cy - radius, cx + radius, cy + radius};
    HPEN pen = CreatePen(PS_SOLID, std::max(1, width), colour);
    HGDIOBJ oldPen = SelectObject(dc, pen);
    HGDIOBJ oldBrush = SelectObject(dc, GetStockObject(NULL_BRUSH));
    const int corner = std::max(4, radius / 2);
    RoundRect(dc, box.left, box.top, box.right, box.bottom, corner, corner);
    SelectObject(dc, oldBrush);
    SelectObject(dc, oldPen);
    DeleteObject(pen);
}

// The A value lives on a half-integer grid, so it prints without trailing zeros.
std::string formatAValue(double value) {
    char buffer[32]{};
    std::snprintf(buffer, sizeof(buffer), "%.2f", value);
    std::string text(buffer);
    while (text.size() > 1 && text.back() == '0') text.pop_back();
    if (!text.empty() && text.back() == '.') text.pop_back();
    return text;
}

std::wstring formatAValueW(double value) {
    const std::string text = formatAValue(value);
    return std::wstring(text.begin(), text.end());
}

std::wstring signedValue(double value) {
    return value > 0.0 ? L"+" + formatAValueW(value) : formatAValueW(value);
}

std::wstring signedDecimal(double value) {
    if (value == 0.0) value = 0.0;  // never "+-0.0"
    std::wostringstream out;
    if (std::fabs(value) < 0.05) value = 0.0;
    if (value > 0.0) out << L'+';
    out << std::fixed << std::setprecision(1) << value;
    return out.str();
}

double normalizeAValue(double value) {
    const double bounded = std::clamp(value, -40.0, 40.0);
    const double rounded = std::round(bounded / kAValueStep) * kAValueStep;
    return rounded == 0.0 ? 0.0 : rounded;
}

const wchar_t* outcomeText(Outcome outcome) {
    switch (outcome) {
    case Outcome::RedWin: return L"红胜";
    case Outcome::BlackWin: return L"黑胜";
    case Outcome::Draw: return L"平局";
    default: return L"进行中";
    }
}

// The score's own colour: red favours Red, grey favours Black, green is level.
COLORREF scoreColour(double value) {
    return value > 0.0 ? kRedSoft : (value < 0.0 ? RGB(174, 181, 195) : kGreen);
}

// Both sides are the user's outside a game; during one, only their own is -- and
// in a game between two engines, neither is.
bool humanToMove() {
    if (g_position.gameOver()) return false;
    if (g_game.phase != GamePhase::Playing) return true;
    if (g_game.kind == GameKind::AiVsAi) return false;
    return g_position.sideToMove() == g_game.human;
}

bool aiToMove() {
    if (g_game.phase != GamePhase::Playing || g_position.gameOver()) return false;
    if (g_game.kind == GameKind::AiVsAi) return true;
    return g_position.sideToMove() != g_game.human;
}

int firstAvailable(Player player) {
    for (int n = 1; n <= 9; ++n) {
        if (g_position.remaining(player, n) > 0) return n;
    }
    return 1;
}

std::wstring widen(const std::string& text) {
    std::wstring result;
    result.reserve(text.size());
    for (unsigned char c : text) result.push_back(static_cast<wchar_t>(c));
    return result;
}

// ---------------------------------------------------------------------------
// The record and the position on screen
// ---------------------------------------------------------------------------
EngineAnalysisView& currentAnalysis() {
    return g_record.node(g_record.current()).analysis;
}

// Rebuild the position by replaying the tree from the root.  A record is the
// source of truth: the position is derived, never edited in place, so what the
// board shows and what the tree says can never disagree.
void rebuildPosition() {
    g_position.reset();
    g_position.setRuleset(g_ruleset);
    for (int id : g_record.line(g_record.current())) {
        const Move move = g_record.node(id).move;
        if (isPass(move)) {
            g_position.pass();
        } else if (!g_position.play(move)) {
            break;  // a corrupt record must not spin
        }
    }
    if (humanToMove()) g_selected = firstAvailable(g_position.sideToMove());
}

// A finished position is not a search problem: the rules decide its value, and they
// decide it exactly.  Written as an analysis, the statement is "this is proven".
EngineAnalysisView terminalView() {
    EngineAnalysisView view;
    view.valid = true;
    view.proven = true;
    const Outcome outcome = g_position.outcome(g_aValue);
    const double redRate = outcome == Outcome::RedWin ? 1.0
                           : outcome == Outcome::BlackWin ? 0.0 : 0.5;
    const double redScore = g_position.finalScore(g_aValue);
    const bool redToMove = g_position.sideToMove() == Player::Red;
    view.winrate = redToMove ? redRate : 1.0 - redRate;
    view.hasScore = true;
    view.averageScore = redToMove ? redScore : -redScore;
    // Who owns each cell at the end is the board itself, in the frame the map is
    // published in (from the side to move), so the last position of a game shows its
    // numbers and its map without asking the engine -- it has nothing to search.
    const float sign = redToMove ? 1.0f : -1.0f;
    for (int cell = 0; cell < kCells; ++cell) {
        view.ownership[static_cast<std::size_t>(cell)] =
            static_cast<float>(g_position.scoreCell(cell)) * sign;
    }
    view.hasOwnership = true;
    return view;
}

// Give the node that ended the game its exact value.  Nothing ever searches a
// position with no move in it, so without this the last move was the one row in the
// record with no colour, and the chart stopped at the last estimate instead of at
// the result.
void recordResultIfOver() {
    if (!g_position.gameOver()) return;
    EngineAnalysisView view = terminalView();
    // A record written by a traditional search must keep that identity even at
    // the terminal position, where the value comes from the rules rather than
    // from a search.  The panel then stays the search panel after a reload.
    if (searchDisplay()) {
        view.kind = "shuyi_prob";
        ProbMode mode = g_probMode;
        if (g_game.kind == GameKind::AiVsAi && g_searchSlot >= 1 && g_searchSlot <= 2) {
            mode = g_ai[g_searchSlot - 1].probMode;
        }
        view.mode = probModeName(mode);
    }
    g_record.setAnalysis(g_record.current(), std::move(view), g_analysisRun);
    g_recordDirty = true;
}

void clearAnalysisState() {
    g_analysisOn = false;
    g_analysisFinished = false;
    g_analysisStopping = false;
    g_silentAnalysis = false;
    g_snapshot = false;
    g_analysisNode = -1;
    g_analysisId.clear();
    g_hoverReportId.clear();
    // The rate belongs to the command that measured it.
    g_rateCommand.clear();
    g_rate = 0.0;
}

// Whether the review analysis is a mode that should follow the moves.  True when
// the user started it and has not stopped it; never during a game, where the
// search belongs to whoever is playing it.
bool studying() {
    return g_game.phase != GamePhase::Playing && (g_analysisOn || g_analysisFinished);
}

// The move in the engine's own spelling ("a4 2"), the form `play` takes.
std::string playCommand(Player side, Move move) {
    std::string line = std::string("play ") + (side == Player::Red ? "red" : "black") + " ";
    if (isPass(move)) return line + "pass";
    return line + squareName(move.cell) + " " + std::to_string(static_cast<int>(move.number));
}

// Navigation: the same record, another node.
//
// Stepping forward is a *move* for the engine, not a new position: `play` lets it
// carry the subtree it just searched into the child, so an analysis started there
// continues from the visits the parent's search already spent on it.  Going up (or
// jumping across the tree) has to rebuild the board from the root, which throws
// the tree away -- the numbers then start again and the panel says so.
//
// Analysis is a mode here too: if it was running, it is running at the node you
// land on, and it starts there without a second Space.  That is also what keeps
// the panel honest -- the numbers on screen are the ones this search has, not the
// ones some earlier search left behind, so nothing stale has to be cleared by hand.
//
// Navigating is a change of position, so it ends an automatic run: the run stops
// before the record moves, and the window lands on the node that was asked for
// with whatever the engine still holds for it.  `fromAuto` is the run's own
// stepping, which is the one navigation that must not stop it.
void goToNode(int id, bool fromAuto) {
    // A game is not a review: stepping back through it would let the user replay
    // a move, and the record would grow a branch mid-game.  The rows are still
    // listed; they are just not a way to take the game back.
    if (g_game.phase == GamePhase::Playing) return;
    if (!g_record.contains(id)) return;
    // Clicking the node the window is already on moves nothing: it is a click on
    // a place, not a change of position.
    if (id == g_record.current()) {
        refresh();
        return;
    }
    // An automatic run that this navigation ends is the thing the user just did,
    // so it keeps the status line: "引擎已同步" describes the bookkeeping behind it.
    const bool stoppedRun = !fromAuto && g_auto.active;
    if (!fromAuto) stopAutoAnalysis();
    const int from = g_record.current();
    const bool wasAnalyzing = studying();
    sendEngineStopIfRunning();
    // The move is spelled before the record moves: the side to move at the child
    // is the opponent's, so depth is what says whose move it was.
    const int ply = g_record.depth(id) - 1;
    const Player mover = (ply % 2 == 0) ? Player::Red : Player::Black;
    const Move move = g_record.node(id).move;
    const bool forward = g_engineClient.running() && g_record.parentOf(id) == from;
    clearAnalysisState();
    g_record.select(id);
    rebuildPosition();
    recordResultIfOver();
    g_enginePending = false;
    g_pendingReplyId.clear();
    g_thinking = false;
    if (g_engineChoice != EngineChoice::Off && g_engineReady) {
        if (forward) {
            sendEngine(playCommand(mover, move));
            ++g_analysisRun;
        } else {
            syncEnginePosition();
        }
    }
    if (stoppedRun) g_engineMessage = L"自动分析已停止";
    refresh(true);
    // 自动分析 drives the search of every point itself; starting another one here
    // would double it up.
    if (g_auto.active) return;
    if (wasAnalyzing && !g_position.gameOver()) startEngineAnalysis();
    // One step forward is a `play` too, so the engine's tree moved with it: a
    // paused analysis shows the numbers it already has for the child.
    else if (forward) requestAnalysisSnapshot();
}

void sendEngineStopIfRunning() {
    if (g_engineClient.running()) g_engineClient.send("stop");
}

// Plays `move` from the node on screen.  The record is updated first, then the
// position is rebuilt from it, then the engine is told -- one order everywhere,
// so the three can never drift apart.
void recordMove(Move move, Player mover) {
    // A move changes the position, so it ends an automatic run before anything
    // else looks at the record: the run's search must not outlive the position it
    // was searching, and its next step must not fire into the new board.
    stopAutoAnalysis();
    // Analysis is a mode, not a one-off: it continues on the new position unless
    // the user had stopped it.  A run that reached the visit cap is not a stop --
    // the new position has its own budget, and has not spent a visit of it.
    // During a game there is no analysis to continue: the engine is the opponent.
    const bool wasAnalyzing = studying();
    const int from = g_record.current();
    int id = g_record.play(from, move);
    g_recordDirty = true;
    // `play` may carry the subtree of this move over into the new position, in
    // which case the analysis continues where the parent's search left it.  It may
    // also rebuild the tree.  Either way the numbers from here on belong to a new
    // run, and are compared with that run's own figures, not with the old ones.
    ++g_analysisRun;
    // Every engine that is following the game has to hear about the move: the
    // review engine, or both sides of an AI game -- the side that just searched
    // (whose tree `play` carries into the new position) and the side that will
    // search next (whose board would otherwise lag behind).
    //
    // Which of the two is `aiGameRunning()`, not "is the record an AI game": a game
    // that has ended keeps its record and its two names, but its two processes are
    // stopped and the review engine is the one on the board.  Sending the move to
    // the stopped pair left the review engine a move behind, and the next `analyze`
    // came back "wrong side to move" (the branch taken in a finished AI game).
    const auto announce = [](Player side, Move played) {
        if (aiGameRunning()) {
            for (AiEngine& ai : g_ai) {
                if (!ai.client.running()) continue;
                ai.client.send("stop");
                ai.client.send(playCommand(side, played));
            }
            return;
        }
        if (!g_engineClient.running()) return;
        g_engineClient.send("stop");
        g_engineClient.send(playCommand(side, played));
    };
    g_enginePending = false;
    g_analysisFinished = false;
    announce(mover, move);
    rebuildPosition();
    // A forced pass is a real move in this game (blocking rule): without a node
    // for it the record could not reproduce the position.
    int guard = 0;
    while (g_position.mustPass() && guard++ < 2) {
        const Player side = g_position.sideToMove();
        id = g_record.play(id, Move(kPassCell, kPassNumber));
        announce(side, Move(kPassCell, kPassNumber));
        rebuildPosition();
    }
    recordResultIfOver();
    clearAnalysisState();
    g_treeScroll = treeScrollFor(g_record.current());
    refresh(true);
    if (wasAnalyzing && !g_position.gameOver() && !g_enginePending) startEngineAnalysis();
    // A paused analysis still shows what the engine knows about the position the
    // move led to: `play` carried its subtree there.
    else if (g_game.phase != GamePhase::Playing) requestAnalysisSnapshot();
    if (g_game.phase == GamePhase::Playing) {
        if (g_position.gameOver()) {
            endGame(GameEnd::Stones);
        } else if (g_game.kind == GameKind::AiVsAi) {
            // Two machines: the next one starts as soon as this move is on the
            // record.  Nothing waits for a human, so nothing has to be asked.
            aiGameStep();
        } else if (humanToMove()) {
            // The engine just moved: its tree is rooted here, so this search costs
            // what the move already spent on it and runs while the user thinks.
            startSilentAnalysis();
        }
    }
}

// ---------------------------------------------------------------------------
// External engine client
// ---------------------------------------------------------------------------
const char* engineChoiceName(EngineChoice choice) {
    switch (choice) {
    case EngineChoice::Mcts: return "mcts";
    case EngineChoice::MctsNn: return "mcts_nn";
    case EngineChoice::Prob: return "prob";
    default: return "off";
    }
}

const char* probModeName(ProbMode mode) {
    switch (mode) {
    case ProbMode::V0: return "v0";
    case ProbMode::V4E: return "v4e";
    case ProbMode::V5: return "v5";
    case ProbMode::V4:
    default: return "v4";
    }
}

std::wstring probModeLabel(ProbMode mode) {
    switch (mode) {
    case ProbMode::V0: return L"V0";
    case ProbMode::V4E: return L"V4-E";
    case ProbMode::V5: return L"V5";
    case ProbMode::V4:
    default: return L"V4";
    }
}

bool parseProbMode(const std::string& text, ProbMode& out) {
    if (text == "v0") {
        out = ProbMode::V0;
        return true;
    }
    if (text == "v4") {
        out = ProbMode::V4;
        return true;
    }
    if (text == "v4e" || text == "v4-e") {
        out = ProbMode::V4E;
        return true;
    }
    if (text == "v5") {
        out = ProbMode::V5;
        return true;
    }
    return false;
}

std::wstring fileNameOf(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    const std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
    return widen(name);
}

// What the record calls the machine on one side: the model it loaded, or the
// model-free route's own name.  The human's side is 你, which is not a file.
std::wstring engineSideName(EngineChoice choice, const std::string& model,
                            ProbMode probMode = ProbMode::V5) {
    if (choice == EngineChoice::Mcts) return L"MCTS";
    if (choice == EngineChoice::MctsNn) {
        if (model.empty()) return L"MCTS + 网络";
        return fileNameOf(model);
    }
    if (choice == EngineChoice::Prob) return L"传统 " + probModeLabel(probMode);
    return L"—";
}

// What the search has spent on this position, and how fast it is spending it.
// The model is the user's own choice, so naming it in the panel told them nothing
// they had not just selected; the effort is the number that changes while they
// watch, and the one that explains why an estimate is what it is.
//
// `rate` is only known while a search is running, and only for the position it is
// running on: it is measured between snapshots (see noteSnapshotRate), so a
// record read from a file has visits but no speed.
std::wstring analysisEffortText(const EngineAnalysisView& view, double rate) {
    // A solved position was not sampled: it has an answer and a node count, and a
    // rate would be a number about the clock, not about the search.
    if (analysisIsExact(view)) {
        return L"精确解算 · " + formatVisits(view.nodes) + L" 节点";
    }
    std::wstring text = formatVisits(view.visits) + L" 次";
    if (rate > 0.0) {
        text += L" · " + formatVisits(static_cast<long long>(std::llround(rate))) + L"/秒";
    }
    if (view.proven && view.hasScore) text += L" · 已解算";
    if (view.backend == "cuda") text += L" · GPU";
    return text;
}

// Visits per second, from the change between two snapshots of the same command.
// Both numbers are the engine's about that command, so whatever the tree held when
// the search started is the baseline, not part of the rate.
void noteSnapshotRate(const std::string& commandId, const EngineAnalysisView& view) {
    if (commandId != g_rateCommand || view.visits < g_rateVisits ||
        view.elapsedMs < g_rateMs) {
        g_rateCommand = commandId;
        g_rateVisits = view.visits;
        g_rateMs = view.elapsedMs;
        return;
    }
    // A window long enough not to jump on every snapshot, short enough to follow a
    // change of speed.
    const long long elapsed = view.elapsedMs - g_rateMs;
    if (elapsed < 400) return;
    g_rate = (view.visits - g_rateVisits) * 1000.0 / static_cast<double>(elapsed);
    g_rateVisits = view.visits;
    g_rateMs = view.elapsedMs;
}

// The speed to show next to a position: only the search that is running now has
// one, and only for the position it is running on.
double liveRate() {
    if (!g_analysisOn || g_analysisNode != g_record.current()) return 0.0;
    return g_rate;
}

// The last command without the id it was tagged with, for a message that names it:
// "analyze red 1000" says what the window did, "7 analyze red 1000" does not.
std::string commandLabel(const std::string& line) {
    const std::size_t space = line.find(' ');
    if (space == std::string::npos || space > 9) return line;
    if (line.find_first_not_of("0123456789") != space) return line;
    return line.substr(space + 1);
}

bool sendEngine(const std::string& line) {
    if (!g_engineClient.running()) return false;
    g_lastEngineCommand = line;
    const std::size_t space = line.find(' ');
    if (space != std::string::npos && space <= 9 && line.find_first_not_of("0123456789") == space) {
        const std::string id = line.substr(0, space);
        g_commandLabels[id] = commandLabel(line);
        // A label is only useful while its command is one the window could still report on.
        // There used to be a 256-entry cap that cleared the whole map: a long hover
        // session (one tagged report per new mark) could reach it in the middle of a
        // search and lose the name of the in-flight command, so its refusal was then
        // blamed on the last untagged line (usually "set_hover none").  Keep only the
        // ids a refusal can still be about, plus the one being sent now.
        for (auto it = g_commandLabels.begin(); it != g_commandLabels.end();) {
            if (it->first == id || it->first == g_analysisId || it->first == g_pendingReplyId ||
                it->first == g_hoverReportId) {
                ++it;
            } else {
                it = g_commandLabels.erase(it);
            }
        }
    }
    return g_engineClient.send(line);
}

// ---------------------------------------------------------------------------
// Engine slots
//
// Three programs can be alive over a session: the review engine (slot 0), and the
// two sides of an AI-vs-AI game (slots 1 and 2).  Only one of them searches at a
// time, which is what lets the rest of this file keep one "search in flight" --
// `g_analysisId`, `g_analysisNode`, `g_pendingReplyId` -- as long as the slot it
// belongs to travels with it.
// ---------------------------------------------------------------------------
EngineClient& clientAt(int slot) {
    if (slot == 1) return g_ai[0].client;
    if (slot == 2) return g_ai[1].client;
    return g_engineClient;
}

bool sendTo(int slot, const std::string& line) {
    EngineClient& client = clientAt(slot);
    return client.running() && client.send(line);
}

// Whether an AI-vs-AI game is running.  It is the only state in which the two AI
// engines are alive.
bool aiGameRunning() {
    return g_game.kind == GameKind::AiVsAi && g_game.phase == GamePhase::Playing;
}

// Whether the search's numbers belong on screen.  They are advice while a human
// plays against the engine, so a human-vs-AI game keeps them off the board; an
// AI-vs-AI game has nobody to advise, and hiding them was not asked for.
bool showsAnalysisNow() {
    if (g_game.phase != GamePhase::Playing) return true;
    return g_game.kind == GameKind::AiVsAi;
}

// The engine on screen is a depth-first search, not an MCTS tree.  Its data has
// no win rate, no candidate rows and no per-cell marks; drawing any of them
// would be the window inventing a shape the engine never sent.  In an AI game
// the engine that is thinking owns the panel, so its capabilities decide.
bool searchDisplay() {
    if (g_game.phase == GamePhase::Playing && g_game.kind == GameKind::AiVsAi &&
        g_searchSlot >= 1 && g_searchSlot <= 2) {
        return g_ai[g_searchSlot - 1].searchOnly;
    }
    // A record written by the traditional engine keeps its own display after the
    // engine is gone: the file carries the engine's name with each analysis.
    return g_engineSearchOnly || currentAnalysis().kind == "shuyi_prob";
}

int slotForSide(Player side) { return side == Player::Red ? 1 : 2; }

const SidePlan& planForSide(Player side) {
    return side == Player::Red ? g_game.red : g_game.black;
}

void applyEngineAnalysis(int node, const std::string& payload, const std::string& commandId) {
    EngineAnalysisView view;
    std::string error;
    if (!parseAnalysis(payload, view, &error)) {
        g_engineMessage = L"引擎分析数据无法解析：" + widen(error);
        return;
    }
    // Whatever produced this analysis -- a search update or a `report` -- if it
    // answers for the cell under the pointer, the board can paint it.
    noteHoverOwnership(view);
    noteSnapshotRate(commandId, view);
    // A snapshot is not a search, and a stop still draining its last `info` already
    // belongs to the pause: neither may claim the position is still being analysed.
    // An automatic run keeps its own "自动分析 k/n" line instead.
    if (!g_snapshot && !g_auto.active && g_analysisOn && !g_analysisStopping) {
        g_engineMessage = g_enginePending ? L"引擎思考中…" : L"分析中…";
    }
    if (!g_record.contains(node)) return;
    // An empty tree says nothing: a snapshot of a position the engine never searched
    // must not wipe the numbers already cached for it.
    if (view.visits <= 0 && !view.proven) return;
    RecordNode& target = g_record.node(node);
    // A report is what the tree happens to hold, not new work: it must not replace
    // a deeper analysis the record already carries (from a file, or from a search
    // whose tree was rebuilt since).
    if (g_snapshot && target.analysis.valid && !analysisIsExact(view) &&
        (target.analysis.proven || view.visits < target.analysis.visits)) {
        return;
    }
    if (!analysisReplaces(view, g_analysisRun, target.analysis, target.run)) return;
    g_record.setAnalysis(node, std::move(view), g_analysisRun);
    g_recordDirty = true;
}

void startEngineAnalysis(int visits) {
    if (g_engineChoice == EngineChoice::Off || !g_engineClient.running() || g_position.gameOver()) return;
    // Never during a game: the numbers would be advice.
    if (g_game.phase == GamePhase::Playing) return;
    g_enginePending = false;
    sendEngine("stop");
    g_silentAnalysis = false;
    g_snapshot = false;
    g_analysisOn = true;
    g_analysisFinished = false;
    g_analysisStopping = false;
    // A new `analyze` restarts the node count even though the engine keeps its
    // transposition table.  Without a new run id the first snapshots of the
    // restart are "smaller than the cached ones" and are thrown away, so Space
    // looked dead until the new search passed the old node total.
    ++g_analysisRun;
    g_analysisNode = g_record.current();
    // Tag the command: the engine echoes the id on every `info` line, so the
    // window can tell this search's numbers from whatever the previous one was
    // still sending when the position changed.
    g_analysisId = std::to_string(++g_commandId);
    sendEngine(g_analysisId + " analyze " +
               std::string(g_position.sideToMove() == Player::Red ? "red" : "black") + " " +
               std::to_string(std::max(0, visits)));
    g_engineMessage = visits > 0 ? L"分析中" : L"分析中（不限访问）";
    refresh();
}

void startEngineAnalysis() { startEngineAnalysis(g_analysisVisits); }

// Publishes what the engine's tree already says about the position on screen.
// `play` carries the searched subtree into the child, so after a move the engine
// holds numbers for the new position even while the analysis is paused.  The
// request is `report`, not `analyze`: an analysis budget is a total to reach, so a
// budget the tree has not spent is a budget to search -- that is how stepping
// through a record used to spend visits with the analysis switched off.  `report`
// answers with the tree as it stands and nothing else; when there is no tree for
// this position the numbers already in the record stay, which is the truth.
void requestAnalysisSnapshot() {
    if (!g_engineReports) return;
    if (g_game.phase == GamePhase::Playing) return;
    if (g_engineChoice == EngineChoice::Off || !g_engineClient.running() || !g_engineReady) return;
    if (g_position.gameOver()) return;
    if (g_analysisOn || g_enginePending || g_silentAnalysis) return;
    g_analysisNode = g_record.current();
    g_analysisId = std::to_string(++g_commandId);
    g_snapshot = true;
    sendEngine(g_analysisId + " report");
}

// The same request for a run that is only paused or finished: a switch that
// changes what a snapshot *contains* (ownership) has to be able to ask again.
// Never while a search is in flight -- `report` stops it -- and never during an
// automatic run or a game's silent search, which own the engine themselves.
bool requestFilledSnapshot() {
    if (!g_engineReports || !g_engineReady || g_engineChoice == EngineChoice::Off) return false;
    if (!g_engineClient.running() || g_position.gameOver()) return false;
    if (g_enginePending || g_silentAnalysis || g_auto.active) return false;
    if (g_analysisOn && !g_analysisFinished) return false;
    g_analysisNode = g_record.current();
    g_analysisId = std::to_string(++g_commandId);
    g_snapshot = true;
    return sendEngine(g_analysisId + " report");
}

// A game's own search, run while the user is to move.  Nothing is drawn from it:
// it exists so that every position of the game has an analysis once the game is
// over.  `play` left the engine's tree rooted here, so the visits the opponent's
// move already received are not paid for twice.
void startSilentAnalysis() {
    if (g_game.phase != GamePhase::Playing) return;
    if (g_engineChoice == EngineChoice::Off || !g_engineClient.running() || !g_engineReady) return;
    if (g_position.gameOver() || !humanToMove()) return;
    g_enginePending = false;
    sendEngine("stop");
    g_analysisOn = false;
    g_analysisFinished = false;
    g_silentAnalysis = true;
    g_snapshot = false;
    g_analysisNode = g_record.current();
    g_analysisId = std::to_string(++g_commandId);
    // A clock-budgeted game has no visit count for this search to stop at: it runs
    // while the user thinks, and the move itself is what stops it.
    const int limit = g_game.budget == SideBudget::TimeMs ? 0 : std::max(1, g_game.visits);
    sendEngine(g_analysisId + " analyze " +
               std::string(g_position.sideToMove() == Player::Red ? "red" : "black") + " " +
               std::to_string(limit));
}

void stopEngineAnalysis() {
    g_analysisOn = false;
    g_analysisStopping = true;
    sendEngineStopIfRunning();
    g_engineMessage = g_analysisFinished ? L"已达访问上限" : L"已暂停";
    refresh();
}

// Space: start, stop, or continue past the limit.  Stopping keeps the numbers on
// screen -- they are still the best information about this position.
void toggleAnalysis() {
    // Space is the analysis switch, and an automatic run is using it: the first
    // press stops the run, a second one studies the position by hand.
    if (g_auto.active) {
        stopAutoAnalysis();
        return;
    }
    if (g_position.gameOver() || g_engineChoice == EngineChoice::Off) return;
    // The engine is the opponent during a game; there is nothing to study.
    if (g_game.phase == GamePhase::Playing) return;
    // Space must not cancel a move the computer is in the middle of choosing.
    if (g_enginePending) return;
    if (g_analysisOn) {
        stopEngineAnalysis();
        return;
    }
    if (!g_engineReady) return;
    // Continuing after a finished run ignores the budget: the visit limit is a
    // stopping point, not a cap on what may be searched.
    startEngineAnalysis(g_analysisFinished ? 0 : g_analysisVisits);
}

// ---------------------------------------------------------------------------
// 自动分析
// ---------------------------------------------------------------------------
// One search per position on the main line, in order.  The tree is inherited as a
// matter of course: stepping forward is a `play`, and the engine carries the
// searched subtree into the child, so every point starts from what the previous
// one found instead of from nothing.
int autoTopVisits(const EngineAnalysisView& view) {
    int top = 0;
    for (const AnalysisCandidateView& candidate : view.candidates) {
        top = std::max(top, candidate.visits);
    }
    for (int cell = 0; cell < kCells; ++cell) {
        if (view.hasCell[cell]) top = std::max(top, view.cells[cell].visits);
    }
    return top;
}

void autoAnalysisStep() {
    if (!g_auto.active) return;
    if (g_auto.next >= g_auto.nodes.size()) {
        g_auto.active = false;
        g_auto.nodes.clear();
        g_analysisOn = false;
        g_analysisFinished = true;
        g_engineMessage = L"自动分析完成";
        refresh();
        return;
    }
    const int node = g_auto.nodes[g_auto.next];
    if (!g_record.contains(node)) {
        stopAutoAnalysis();
        return;
    }
    if (node != g_record.current()) {
        goToNode(node, true);
        if (g_record.current() != node) {
            stopAutoAnalysis();
            return;
        }
    }
    if (g_position.gameOver()) {
        // A finished position has no search: the rules already decided its value.
        ++g_auto.next;
        autoAnalysisStep();
        return;
    }
    g_analysisNode = node;
    g_analysisId = std::to_string(++g_commandId);
    g_analysisOn = true;
    g_analysisFinished = false;
    g_analysisStopping = false;
    g_silentAnalysis = false;
    g_snapshot = false;
    g_auto.stopPending = false;
    g_auto.deadline = 0;
    const std::string turn = g_position.sideToMove() == Player::Red ? "red" : "black";
    switch (g_auto.budget) {
    case AutoBudget::Visits:
        sendEngine(g_analysisId + " analyze " + turn + " " +
                   std::to_string(std::max(1, g_auto.visits)));
        break;
    case AutoBudget::TimeMs:
        // The engine has no clock for an analysis, so the deadline stops it.
        g_auto.deadline = GetTickCount() + std::max(50, g_auto.timeMs);
        sendEngine(g_analysisId + " analyze " + turn + " 0");
        break;
    case AutoBudget::TopVisits:
        // No visit total is known in advance: the first candidate's count is what
        // ends this point.
        sendEngine(g_analysisId + " analyze " + turn + " 0");
        break;
    }
    g_engineMessage = L"自动分析 " + std::to_wstring(g_auto.next + 1) + L"/" +
                      std::to_wstring(g_auto.nodes.size());
    refresh();
}

void autoAnalysisAdvance() {
    if (!g_auto.active) return;
    ++g_auto.next;
    autoAnalysisStep();
}

void stopAutoAnalysis() {
    if (!g_auto.active) return;
    g_auto.active = false;
    g_auto.nodes.clear();
    g_auto.deadline = 0;
    g_auto.stopPending = false;
    // The run owns the search it started: leaving it going would be the same trick
    // this mode exists to avoid -- work nobody asked for.
    if (g_analysisOn) {
        sendEngineStopIfRunning();
        g_analysisStopping = true;
    }
    g_analysisOn = false;
    g_analysisFinished = false;
    g_engineMessage = L"自动分析已停止";
    refresh();
}

// A range of plies on the trunk, and how much search each of them gets.  `value`
// is visits for Visits and TopVisits, seconds per point for TimeMs.
void startAutoAnalysis(int from, int to, AutoBudget budget, int value) {
    if (g_game.phase == GamePhase::Playing) return;
    if (g_engineChoice == EngineChoice::Off || !g_engineClient.running() || !g_engineReady) {
        g_engineMessage = L"自动分析需要引擎：在 引擎 菜单里选一个";
        refresh();
        return;
    }
    std::vector<int> nodes;
    nodes.push_back(g_record.root());
    for (int id : g_record.mainLine(g_record.root())) nodes.push_back(id);
    g_auto.nodes.clear();
    for (int id : nodes) {
        const int ply = g_record.depth(id);
        if (ply >= from && ply <= to) g_auto.nodes.push_back(id);
    }
    if (g_auto.nodes.empty()) {
        g_engineMessage = L"自动分析：这个范围里没有可分析的局面";
        refresh();
        return;
    }
    g_auto.active = true;
    g_auto.budget = budget;
    g_auto.visits = std::max(1, value);
    g_auto.topVisits = std::max(1, value);
    g_auto.timeMs = std::max(50, value * 1000);
    g_auto.next = 0;
    g_auto.deadline = 0;
    g_auto.stopPending = false;
    sendEngineStopIfRunning();
    g_analysisFinished = false;
    g_analysisOn = false;
    autoAnalysisStep();
}

void syncEnginePosition() {
    if (!g_engineClient.running()) return;
    g_enginePending = false;
    g_analysisFinished = false;
    sendEngine("stop");
    sendEngine("clear_board");
    // The engine forgets its tree here, so every number it sends from now on
    // belongs to a new run.
    ++g_analysisRun;
    for (int id : g_record.line(g_record.current())) {
        const Move move = g_record.node(id).move;
        // The side alternates from Red at the root; a pass is a move too.
        const int ply = g_record.depth(id) - 1;
        const char* side = (ply % 2 == 0) ? "red" : "black";
        if (isPass(move)) {
            sendEngine(std::string("play ") + side + " pass");
        } else {
            sendEngine(std::string("play ") + side + " " + squareName(move.cell) + " " +
                       std::to_string(static_cast<int>(move.number)));
        }
    }
    g_engineMessage = L"引擎已同步";
    if (g_analysisOn && !g_position.gameOver()) startEngineAnalysis();
    if (g_game.phase == GamePhase::Playing && humanToMove()) startSilentAnalysis();
}

void stopEngineProcess() {
    g_engineClient.stop();
    g_engineReady = false;
    g_engineReports = false;
    g_engineOwnership = false;
    g_engineSearchOnly = false;
    g_analysisOn = false;
    g_silentAnalysis = false;
    g_enginePending = false;
    g_analysisNode = -1;
    g_engineMessage = L"引擎未启用";
}

// ANSI (what the *A APIs return) <-> UTF-8 (what argv and the engine use).
std::string ansiToUtf8(const std::string& text) {
    if (text.empty()) return text;
    const int wideLength = MultiByteToWideChar(CP_ACP, 0, text.c_str(), -1, nullptr, 0);
    if (wideLength <= 1) return text;
    std::wstring wide(static_cast<std::size_t>(wideLength - 1), L'\0');
    MultiByteToWideChar(CP_ACP, 0, text.c_str(), -1, wide.data(), wideLength);
    const int utf8Length =
        WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), -1, nullptr, 0, nullptr, nullptr);
    if (utf8Length <= 1) return text;
    std::string out(static_cast<std::size_t>(utf8Length - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), -1, out.data(), utf8Length, nullptr, nullptr);
    return out;
}

std::wstring widenUtf8(const std::string& text) {
    if (text.empty()) return std::wstring();
    const int length = MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, nullptr, 0);
    if (length <= 1) return std::wstring();
    std::wstring wide(static_cast<std::size_t>(length - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, wide.data(), length);
    return wide;
}

std::wstring widenAnsi(const std::string& text) {
    if (text.empty()) return std::wstring();
    const int wideLength = MultiByteToWideChar(CP_ACP, 0, text.c_str(), -1, nullptr, 0);
    if (wideLength <= 1) return std::wstring();
    std::wstring wide(static_cast<std::size_t>(wideLength - 1), L'\0');
    MultiByteToWideChar(CP_ACP, 0, text.c_str(), -1, wide.data(), wideLength);
    return wide;
}

std::string narrowUtf8(const std::wstring& text) {
    if (text.empty()) return std::string();
    const int length = WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, nullptr, 0, nullptr, nullptr);
    if (length <= 1) return std::string();
    std::string out(static_cast<std::size_t>(length - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, out.data(), length, nullptr, nullptr);
    return out;
}

std::string trimAscii(const std::string& text) {
    std::size_t begin = 0;
    std::size_t end = text.size();
    while (begin < end && (text[begin] == ' ' || text[begin] == '\t')) ++begin;
    while (end > begin && (text[end - 1] == ' ' || text[end - 1] == '\t')) --end;
    return text.substr(begin, end - begin);
}

// ---------------------------------------------------------------------------
// Model discovery
//
// The window can be started from anywhere, so "models/" relative to the current
// directory is not enough.  Scan a few roots and inside each collect every *.bin
// that lives in a directory called "models".
// ---------------------------------------------------------------------------
std::string exeDirectory() {
    char buffer[MAX_PATH]{};
    const DWORD length = GetModuleFileNameA(nullptr, buffer, MAX_PATH);
    if (length == 0 || length >= MAX_PATH) return std::string();
    std::string path(buffer, length);
    const std::size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? std::string() : path.substr(0, slash);
}

std::string normalizedPath(const std::string& path) {
    char buffer[MAX_PATH]{};
    const DWORD length = GetFullPathNameA(path.c_str(), MAX_PATH, buffer, nullptr);
    if (length == 0 || length >= MAX_PATH) return path;
    std::string result(buffer, length);
    while (!result.empty() && (result.back() == '\\' || result.back() == '/')) result.pop_back();
    return result;
}

bool skipDirectory(const char* name);  // defined below

std::vector<std::string> modelRoots() {
    std::vector<std::string> roots;
    const auto add = [&](const std::string& candidate) {
        if (candidate.empty()) return;
        const std::string full = normalizedPath(candidate);
        if (GetFileAttributesA(full.c_str()) == INVALID_FILE_ATTRIBUTES) return;
        const std::size_t slash = full.find_last_of("\\/");
        const char* base = slash == std::string::npos ? full.c_str() : full.c_str() + slash + 1;
        if (skipDirectory(base)) return;
        for (const std::string& seen : roots) {
            if (_stricmp(seen.c_str(), full.c_str()) == 0) return;
        }
        roots.push_back(full);
    };
    const std::string exe = exeDirectory();
    add(exe);
    add(exe + "\\..");
    char cwd[MAX_PATH]{};
    if (GetCurrentDirectoryA(MAX_PATH, cwd) > 0) add(cwd);
    char env[MAX_PATH * 4]{};
    const DWORD envLength = GetEnvironmentVariableA("SHUYI_MODEL_DIRS", env, sizeof(env));
    if (envLength > 0 && envLength < sizeof(env)) {
        std::string list(env, envLength);
        std::size_t begin = 0;
        while (begin <= list.size()) {
            const std::size_t sep = list.find(';', begin);
            const std::string item =
                list.substr(begin, sep == std::string::npos ? std::string::npos : sep - begin);
            if (!item.empty()) add(item);
            if (sep == std::string::npos) break;
            begin = sep + 1;
        }
    }
    return roots;
}

// The menu has to say which run a file came from: three runs all ship gen_000.bin.
std::string modelLabelFor(const std::string& relative) {
    std::string path = relative;
    for (char& c : path) {
        if (c == '\\') c = '/';
    }
    const std::size_t slash = path.find_last_of('/');
    const std::string file = slash == std::string::npos ? path : path.substr(slash + 1);
    std::string parent = slash == std::string::npos ? std::string() : path.substr(0, slash);
    if (parent.size() >= 7 && parent.compare(parent.size() - 7, 7, "/models") == 0) {
        parent.resize(parent.size() - 7);
    } else if (parent.size() >= 6 && parent.compare(parent.size() - 6, 6, "/model") == 0) {
        parent.resize(parent.size() - 6);
    } else if (parent == "models" || parent == "model") {
        parent.clear();
    }
    if (parent.empty()) return file;
    const std::size_t parentSlash = parent.find_last_of('/');
    const std::string owner =
        parentSlash == std::string::npos ? parent : parent.substr(parentSlash + 1);
    return owner + "/" + file;
}

// The ruleset is a byte in the model header, so read it instead of guessing.
// Training steps from a checkpoint name: b4c32-s34760-d470705.bin -> 34760.
int modelStepsFromName(const std::string& name) {
    const std::size_t at = name.find("-s");
    if (at == std::string::npos) return 0;
    std::size_t i = at + 2;
    long long value = 0;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        value = value * 10 + (name[i] - '0');
        if (value > 1000000000LL) value = 1000000000LL;
        ++i;
    }
    return i == at + 2 ? 0 : static_cast<int>(value);
}

int readModelRuleset(const std::string& utf8Path) {
    std::FILE* file = shuyi::fopenUtf8(utf8Path, "rb");
    if (!file) return -1;
    unsigned char header[48] = {};
    const std::size_t got = std::fread(header, 1, sizeof(header), file);
    std::fclose(file);
    if (got < 12) return -1;
    // v4 keeps the v3 header layout and only grows the global vector, so the
    // rule-set byte is in the same place.
    const bool v5 = std::memcmp(header, "SHUYINN5", 8) == 0;
    const bool v4 = std::memcmp(header, "SHUYINN4", 8) == 0;
    const bool v3 = std::memcmp(header, "SHUYINN3", 8) == 0;
    const bool v2 = std::memcmp(header, "SHUYINN2", 8) == 0;
    if (v5) {
        // The v5 header is fixed at 48 bytes: eight magic bytes, nine u32
        // (version, planes, globals, channels, mid, blocks, attention,
        // kind bits, flags), then the rule set, then features and head count.
        // The rule set therefore sits at 44, not at the 32 of v2/v3/v4.
        if (got < 45) return -1;
        const int ruleset5 = header[44];
        return ruleset5 < static_cast<int>(kRulesetCount) ? ruleset5 : -1;
    }
    if (!v3 && !v4 && !v2) return -1;
    if (v2) return 0;  // v2 has no ruleset byte; those weights are classic
    if (got < 33) return 0;
    const int ruleset = header[32];
    return ruleset < static_cast<int>(kRulesetCount) ? ruleset : -1;
}

bool isOnnxPath(const std::string& path) {
    const std::size_t dot = path.find_last_of('.');
    if (dot == std::string::npos) return false;
    return _stricmp(path.c_str() + dot, ".onnx") == 0;
}

void addModelsWithExtension(const std::string& dir, const char* pattern,
                            const std::string& relative, bool onnx,
                            std::vector<ModelEntry>& out) {
    WIN32_FIND_DATAA findData{};
    HANDLE find = FindFirstFileA((dir + "\\" + pattern).c_str(), &findData);
    if (find == INVALID_HANDLE_VALUE) return;
    do {
        if (findData.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        ModelEntry entry;
        entry.path = dir + "/" + findData.cFileName;
        entry.enginePath = ansiToUtf8(entry.path);
        entry.label = widenAnsi(modelLabelFor(relative + "/" + findData.cFileName));
        entry.onnx = onnx;
        if (onnx) {
            // An .onnx file has no SHUYINN header: the external network has no
            // ruleset byte to read, and inventing one would be guessing.
            entry.ruleset = -1;
            entry.steps = 0;
        } else {
            entry.ruleset = readModelRuleset(entry.enginePath);
            entry.steps = modelStepsFromName(findData.cFileName);
        }
        out.push_back(std::move(entry));
    } while (FindNextFileA(find, &findData));
    FindClose(find);
}

void addModelsInDirectory(const std::string& dir, const std::string& relative,
                          std::vector<ModelEntry>& out) {
    addModelsWithExtension(dir, "*.bin", relative, false, out);
    // The ONNX route is a separate engine with its own model format; listing the
    // files here is what lets the user pick one and have the window start the
    // matching engine instead of handing a .onnx file to the SHUYINN loader.
    addModelsWithExtension(dir, "*.onnx", relative, true, out);
}

bool skipDirectory(const char* name) {
    return _strnicmp(name, "build", 5) == 0 || name[0] == '.' ||
           _stricmp(name, "__pycache__") == 0 || _stricmp(name, "node_modules") == 0 ||
           _stricmp(name, "archive") == 0 || _stricmp(name, "dist") == 0;
}

// Depth-limited walk: collect models from every directory named "models" (the
// mainline convention) or "model" (where the ONNX route keeps its .onnx file).
void walkForModels(const std::string& dir, const std::string& relative, int depth,
                   std::vector<ModelEntry>& out) {
    const std::string base = dir.substr(dir.find_last_of("/\\") + 1);
    if (_stricmp(base.c_str(), "models") == 0 || _stricmp(base.c_str(), "model") == 0) {
        addModelsInDirectory(dir, relative, out);
        return;
    }
    if (depth <= 0) return;
    WIN32_FIND_DATAA findData{};
    HANDLE find = FindFirstFileA((dir + "\\*").c_str(), &findData);
    if (find == INVALID_HANDLE_VALUE) return;
    do {
        if (!(findData.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
        if (skipDirectory(findData.cFileName)) continue;
        const std::string child = relative.empty() ? std::string(findData.cFileName)
                                                   : relative + "/" + findData.cFileName;
        walkForModels(dir + "/" + findData.cFileName, child, depth - 1, out);
    } while (FindNextFileA(find, &findData));
    FindClose(find);
}

std::uint64_t modelFingerprint(const std::string& utf8Path, std::uint64_t* sizeOut) {
    // FNV-1a over the bytes: two copies of one weights file must not become two
    // menu entries that look like a choice between different networks.
    std::FILE* file = shuyi::fopenUtf8(utf8Path, "rb");
    if (!file) return 0;
    std::uint64_t hash = 1469598103934665603ULL;
    std::uint64_t total = 0;
    unsigned char chunk[65536];
    std::size_t got = 0;
    while ((got = std::fread(chunk, 1, sizeof(chunk), file)) > 0) {
        total += got;
        for (std::size_t i = 0; i < got; ++i) {
            hash ^= chunk[i];
            hash *= 1099511628211ULL;
        }
    }
    std::fclose(file);
    if (sizeOut) *sizeOut = total;
    return hash;
}

void scanModels() {
    std::vector<ModelEntry> found;
    // Six levels because a run keeps its weights one generation deeper than it
    // used to: runs/training/<run>/gen_XXX/models/*.bin is five below the repo
    // root, and the walker needs one more to reach the "models" folder itself.
    for (const std::string& root : modelRoots()) walkForModels(root, std::string(), 6, found);
    std::sort(found.begin(), found.end(),
              [](const ModelEntry& a, const ModelEntry& b) { return a.label < b.label; });
    // Keep one entry per distinct file content, preferring the shallower path.
    std::vector<ModelEntry> unique;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> seen;
    const auto depthOf = [](const std::string& path) {
        return static_cast<std::size_t>(std::count(path.begin(), path.end(), '/') +
                                        std::count(path.begin(), path.end(), '\\'));
    };
    for (ModelEntry& entry : found) {
        std::uint64_t size = 0;
        const std::uint64_t print = modelFingerprint(entry.enginePath, &size);
        bool duplicate = false;
        for (std::size_t i = 0; i < seen.size(); ++i) {
            if (seen[i].first != size || seen[i].second != print) continue;
            duplicate = true;
            if (depthOf(entry.path) < depthOf(unique[i].path)) unique[i] = entry;
            break;
        }
        if (!duplicate) {
            seen.emplace_back(size, print);
            unique.push_back(std::move(entry));
        }
    }
    g_modelList = std::move(unique);
}

int modelIndexFor(const std::string& path) {
    for (std::size_t i = 0; i < g_modelList.size(); ++i) {
        if (g_modelList[i].enginePath == path || g_modelList[i].path == path) return static_cast<int>(i);
    }
    const std::string wanted = normalizedPath(path);
    for (std::size_t i = 0; i < g_modelList.size(); ++i) {
        if (normalizedPath(g_modelList[i].path) == wanted) return static_cast<int>(i);
    }
    return -1;
}

const wchar_t* rulesetLabel(Ruleset ruleset) {
    switch (ruleset) {
    case Ruleset::Blocking: return L"阻挡";
    case Ruleset::NoPass: return L"无过手";
    default: return L"现行";
    }
}

const wchar_t* modelRulesetHint(const ModelEntry& entry) {
    // Static buffer: the pointer must outlive the call that builds the label.
    static wchar_t buffer[32];
    if (entry.onnx) return L"ONNX";
    if (entry.ruleset < 0 || entry.ruleset >= kRulesetCount) {
        MultiByteToWideChar(CP_UTF8, 0, "未知", -1, buffer, 32);
        return buffer;
    }
    return rulesetLabel(static_cast<Ruleset>(entry.ruleset));
}

// Fallback when nothing has been picked: for the SHUYINN route, the model with
// the most training steps trained for the rule set in force; for the ONNX route,
// the first .onnx in the scanned directories.  A model of the wrong format is
// never selected silently.
std::string defaultModelPath(bool onnx) {
    char buffer[MAX_PATH]{};
    const DWORD length = GetEnvironmentVariableA("SHUYI_NN_MODEL", buffer, MAX_PATH);
    if (length > 0 && length < MAX_PATH) {
        const std::string fromEnv = ansiToUtf8(std::string(buffer, length));
        if (isOnnxPath(fromEnv) == onnx) return fromEnv;
    }
    if (g_modelList.empty()) scanModels();
    const ModelEntry* best = nullptr;
    for (const ModelEntry& entry : g_modelList) {
        if (entry.onnx != onnx) continue;
        if (onnx) {
            if (!best) best = &entry;
            continue;
        }
        if (entry.ruleset < 0 ||
            !rulesetCompatible(static_cast<Ruleset>(entry.ruleset), g_ruleset)) {
            continue;
        }
        if (!best || entry.steps > best->steps) best = &entry;
    }
    return best ? best->enginePath : std::string();
}

void populateModelMenu() {
    if (!g_modelMenu) return;
    while (GetMenuItemCount(g_modelMenu) > 0) {
        DeleteMenu(g_modelMenu, 0, MF_BYPOSITION);
    }
    if (g_modelList.empty()) {
        AppendMenuW(g_modelMenu, MF_STRING | MF_GRAYED, 0, L"（没有找到模型文件）");
    } else {
        const int count = static_cast<int>(g_modelList.size());
        for (int i = 0; i < count && i < ID_MODEL_LIMIT - ID_MODEL_BASE; ++i) {
            const ModelEntry& entry = g_modelList[i];
            std::wstring label = entry.label;
            label += L"  [";
            label += modelRulesetHint(entry);
            label += L"]";
            UINT flags = MF_STRING;
            if (!g_nnModelPath.empty() && g_nnModelPath == entry.enginePath) flags |= MF_CHECKED;
            AppendMenuW(g_modelMenu, flags, ID_MODEL_BASE + i, label.c_str());
        }
    }
    AppendMenuW(g_modelMenu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(g_modelMenu, MF_STRING, ID_MODEL_RESCAN, L"重新扫描模型目录");
}

void syncModelChecks() {
    if (!g_modelMenu) return;
    const int index = modelIndexFor(g_nnModelPath);
    const int count = static_cast<int>(GetMenuItemCount(g_modelMenu));
    for (int position = 0; position < count; ++position) {
        const UINT id = GetMenuItemID(g_modelMenu, position);
        if (id < static_cast<UINT>(ID_MODEL_BASE) || id >= static_cast<UINT>(ID_MODEL_LIMIT)) continue;
        const bool picked =
            g_engineChoice == EngineChoice::MctsNn && static_cast<int>(id) - ID_MODEL_BASE == index;
        CheckMenuItem(g_modelMenu, id, MF_BYCOMMAND | (picked ? MF_CHECKED : MF_UNCHECKED));
    }
}

void setEngineChoice(EngineChoice choice);

void selectModel(int index) {
    if (index < 0 || index >= static_cast<int>(g_modelList.size())) return;
    const ModelEntry& entry = g_modelList[index];
    if (!entry.onnx &&
        (entry.ruleset < 0 ||
         !rulesetCompatible(static_cast<Ruleset>(entry.ruleset), g_ruleset))) {
        const std::wstring modelLabel = modelRulesetHint(entry);
        const std::wstring gameLabel = rulesetLabel(g_ruleset);
        MessageBoxW(g_hwnd,
                    (L"这个模型是用“" + modelLabel + L"规则”训练的，当前局面是“" + gameLabel +
                     L"规则”。\n\n请先在 规则 菜单切换规则（只能在新局前切换），再选模型。")
                        .c_str(),
                    L"模型与规则不匹配", MB_OK | MB_ICONINFORMATION);
        return;
    }
    g_nnModelPath = entry.enginePath;
    setEngineChoice(EngineChoice::MctsNn);
}

// ---------------------------------------------------------------------------
// Engine program setting and persistence
// ---------------------------------------------------------------------------
std::wstring settingsFilePath() {
    char overridePath[MAX_PATH * 2]{};
    const DWORD overrideLength =
        GetEnvironmentVariableA("SHUYI_UI_INI", overridePath, sizeof(overridePath));
    if (overrideLength > 0 && overrideLength < sizeof(overridePath)) {
        return widenAnsi(std::string(overridePath, overrideLength));
    }
    const std::wstring dir = engineClientDirectory();
    return dir.empty() ? std::wstring(L"shuyi-ui.ini") : dir + L"/shuyi-ui.ini";
}

// Plain `key=value` in UTF-8: the Win32 profile API reads ANSI and would mangle
// this project's folder name.
void loadSettings() {
    g_enginePath.clear();
    const std::wstring file = settingsFilePath();
    std::FILE* handle = shuyi::fopenUtf8(narrowUtf8(file), "rb");
    if (handle) {
        std::string text;
        char buffer[4096];
        for (std::size_t got = std::fread(buffer, 1, sizeof(buffer), handle); got > 0;
             got = std::fread(buffer, 1, sizeof(buffer), handle)) {
            text.append(buffer, got);
        }
        std::fclose(handle);
        std::istringstream lines(text);
        std::string line;
        while (std::getline(lines, line)) {
            if (!line.empty() && line.back() == static_cast<char>(13)) line.pop_back();
            if (line.rfind("engine=", 0) == 0) {
                g_enginePath = widenUtf8(trimAscii(line.substr(7)));
            } else if (line.rfind("analysis_visits=", 0) == 0) {
                g_analysisVisits = std::clamp(std::atoi(line.substr(16).c_str()), 0, 50000000);
            } else if (line.rfind("play_visits=", 0) == 0) {
                g_playVisits = std::clamp(std::atoi(line.substr(12).c_str()), 1, 50000000);
            } else if (line.rfind("a_value=", 0) == 0) {
                const std::string configured = trimAscii(line.substr(8));
                const char* start = configured.c_str();
                char* end = nullptr;
                const double value = std::strtod(start, &end);
                if (end != start && *end == '\0' && std::isfinite(value)) {
                    g_aValue = normalizeAValue(value);
                }
            } else if (line.rfind("ruleset=", 0) == 0) {
                Ruleset parsed = g_ruleset;
                if (parseRuleset(trimAscii(line.substr(8)), parsed)) g_ruleset = parsed;
            } else if (line.rfind("prob_mode=", 0) == 0) {
                ProbMode parsed = g_probMode;
                if (parseProbMode(trimAscii(line.substr(10)), parsed)) g_probMode = parsed;
            } else if (line.rfind("ownership=", 0) == 0) {
                // `1` is what versions before the three-way switch wrote for the
                // only mode there was.
                const std::string mode = trimAscii(line.substr(10));
                if (mode == "current") g_ownership = OwnershipMode::Current;
                else if (mode == "predicted" || mode == "1") g_ownership = OwnershipMode::Predicted;
                else g_ownership = OwnershipMode::Off;
            }
        }
    }
    // A shipped package writes `engine=shuyi_engine.exe`: a relative path is
    // resolved against this executable, not against the launch directory.
    if (!g_enginePath.empty()) {
        const bool absolute = (g_enginePath.size() > 1 && g_enginePath[1] == L':') ||
                              g_enginePath[0] == L'\\' || g_enginePath[0] == L'/';
        if (!absolute) {
            const std::wstring dir = engineClientDirectory();
            if (!dir.empty()) g_enginePath = dir + L"/" + g_enginePath;
        }
    }
    g_engineAuto = g_enginePath.empty();
}

void saveSettings() {
    const std::wstring file = settingsFilePath();
    std::FILE* handle = shuyi::fopenUtf8(narrowUtf8(file), "wb");
    if (handle) {
        std::string text = "# shuyi-ui.ini: engine=<path to any program that speaks the protocol>";
        text += static_cast<char>(10);
        text += "engine=";
        text += narrowUtf8(g_enginePath);
        text += static_cast<char>(10);
        text += "analysis_visits=" + std::to_string(g_analysisVisits);
        text += static_cast<char>(10);
        text += "play_visits=" + std::to_string(g_playVisits);
        text += static_cast<char>(10);
        text += "a_value=" + formatAValue(g_aValue);
        text += static_cast<char>(10);
        text += "ruleset=";
        text += rulesetName(g_ruleset);
        text += static_cast<char>(10);
        text += "prob_mode=";
        text += probModeName(g_probMode);
        text += static_cast<char>(10);
        text += "ownership=";
        const char* ownership = "off";
        if (g_ownership == OwnershipMode::Current) ownership = "current";
        else if (g_ownership == OwnershipMode::Predicted) ownership = "predicted";
        text += ownership;
        text += static_cast<char>(10);
        std::fwrite(text.data(), 1, text.size(), handle);
        std::fclose(handle);
    }
    g_engineAuto = g_enginePath.empty();
}

// The two programs are separate products, so the protocol version is the only
// compatibility promise.  A different version is refused instead of half-working.
constexpr int kUiProtocolVersion = 2;

bool checkProtocol(const EngineProbe& probe, const std::wstring& path) {
    if (!probe.answered) {
        MessageBoxW(g_hwnd, (L"这个程序没有回应 capabilities，看起来不是数弈引擎：\n" + path).c_str(),
                    L"引擎", MB_OK | MB_ICONERROR);
        return false;
    }
    if (probe.proto != std::to_string(kUiProtocolVersion)) {
        MessageBoxW(g_hwnd,
                    (L"引擎的协议版本是 " + widen(probe.proto.empty() ? "?" : probe.proto) +
                     L"，本界面需要 " + std::to_wstring(kUiProtocolVersion) +
                     L"。\n两者是独立程序，必须使用同一协议版本。")
                        .c_str(),
                    L"引擎", MB_OK | MB_ICONERROR);
        return false;
    }
    return true;
}

// The engine the user chose, else the first discovered binary that speaks the
// current protocol.  No answer means no engine: the window does not guess.
// The ONNX front end is deliberately not a default: it needs a .onnx model, and
// choosing it behind the user's back would turn a .bin selection into an error.
std::wstring chooseEnginePath() {
    std::wstring cpuBuild;
    for (const std::wstring& path : engineCandidates()) {
        const EngineProbe probe = probeEngine(path);
        if (!probe.answered || probe.proto != std::to_string(kUiProtocolVersion)) continue;
        if (probe.engine == "numerith_onnx" || probe.engine == "shuyi_prob") continue;
        if (probe.backend == "cuda") return path;
        if (cpuBuild.empty()) cpuBuild = path;
    }
    return cpuBuild;
}

// The traditional engine has its own binary.  A pinned program is used only when
// its capabilities say it really is that engine; otherwise the discovery order
// decides, so a pinned shuyi_engine.exe cannot be handed `set_mode v4`.
std::wstring chooseProbEnginePath() {
    if (!g_enginePath.empty()) {
        const EngineProbe pinned = probeEngine(g_enginePath);
        if (pinned.answered && pinned.proto == std::to_string(kUiProtocolVersion) &&
            pinned.engine == "shuyi_prob") {
            return g_enginePath;
        }
    }
    for (const std::wstring& path : probEngineCandidates()) {
        const EngineProbe probe = probeEngine(path);
        if (!probe.answered || probe.proto != std::to_string(kUiProtocolVersion)) continue;
        if (probe.engine != "shuyi_prob") continue;
        return path;
    }
    return std::wstring();
}

// The ONNX front end is a separate product with its own model format.  It is
// found only when an .onnx model is in play, never as the generic default.  The
// path is checked by the caller's capabilities probe; probing here as well would
// load the 72 MB model twice before the window even starts the engine.
std::wstring findOnnxEngine() {
    const std::vector<std::wstring> candidates = onnxEngineCandidates();
    return candidates.empty() ? std::wstring() : candidates.front();
}

bool isOnnxModelPath(const std::string& path) { return isOnnxPath(path); }

// Which program can load this model.  A user setting only wins when its
// capabilities agree with the model format; otherwise the matching route is
// discovered, so switching between .bin and .onnx does not require editing the
// ini file.
std::wstring enginePathForModel(const std::string& model) {
    const bool wantOnnx = isOnnxModelPath(model);
    if (!g_enginePath.empty()) {
        const EngineProbe probe = probeEngine(g_enginePath);
        if (probe.answered && probe.engine != "shuyi_prob" &&
            (probe.engine == "numerith_onnx") == wantOnnx) {
            return g_enginePath;
        }
    }
    return wantOnnx ? findOnnxEngine() : chooseEnginePath();
}

bool startEngineProcess() {
    if (g_engineChoice == EngineChoice::Off) return false;
    stopEngineProcess();

    // Pick the program first: a .onnx path belongs to the ONNX front end, a .bin
    // path to the mainline engine.  An explicit setting is only accepted when it
    // matches the format, so a pinned engine cannot silently receive the wrong
    // kind of model.
    std::wstring enginePath;
    if (g_engineChoice == EngineChoice::Prob) {
        // The traditional engine is its own program and its own build.  It is
        // never substituted for MCTS and vice versa.
        enginePath = chooseProbEnginePath();
    } else if (g_engineChoice == EngineChoice::MctsNn) {
        if (!g_nnModelPath.empty()) {
            enginePath = enginePathForModel(g_nnModelPath);
        } else if (!g_enginePath.empty()) {
            const EngineProbe pinned = probeEngine(g_enginePath);
            if (pinned.answered && pinned.engine != "shuyi_prob") enginePath = g_enginePath;
        }
        if (enginePath.empty()) enginePath = chooseEnginePath();
    } else {
        // The model-free MCTS route is the mainline engine's; the ONNX front end
        // has no model-free mode, so it is never selected for this choice.
        if (!g_enginePath.empty()) {
            const EngineProbe pinned = probeEngine(g_enginePath);
            if (pinned.answered && pinned.engine != "numerith_onnx" &&
                pinned.engine != "shuyi_prob") {
                enginePath = g_enginePath;
            }
        }
        if (enginePath.empty()) enginePath = chooseEnginePath();
    }

    if (enginePath.empty()) {
        if (g_engineChoice == EngineChoice::Prob) {
            g_engineMessage =
                L"没有找到 shuyi_prob_engine.exe：把它放到程序旁边，或 引擎 → 选择引擎程序… 指定它";
        } else if (g_engineChoice == EngineChoice::MctsNn && !g_nnModelPath.empty() &&
                   isOnnxModelPath(g_nnModelPath)) {
            g_engineMessage =
                L"没有找到 numerith_onnx_engine.exe：把它放到程序旁边，或 引擎 → 选择引擎程序… 指定它";
        } else {
            g_engineMessage = L"没有找到可用的引擎";
        }
        g_engineChoice = EngineChoice::Off;
        return false;
    }

    const EngineProbe probe = probeEngine(enginePath);
    if (!checkProtocol(probe, enginePath)) {
        g_engineChoice = EngineChoice::Off;
        return false;
    }

    const bool onnxEngine = probe.engine == "numerith_onnx";
    if (g_engineChoice == EngineChoice::MctsNn) {
        if (g_nnModelPath.empty()) g_nnModelPath = defaultModelPath(onnxEngine);
        if (g_nnModelPath.empty()) {
            g_engineMessage =
                onnxEngine
                    ? L"没有可用的 .onnx 模型：把 numerith_fp32.onnx 放进 model/（或 引擎 → 重新扫描模型目录）"
                    : L"没有可用模型：把 b<blocks>c<channels>-s<steps>-d<data>.bin 放进 "
                      L"models/（或引擎菜单 → MCTS + 网络 → 重新扫描）";
            g_engineChoice = EngineChoice::Off;
            return false;
        }
        if (isOnnxModelPath(g_nnModelPath) != onnxEngine) {
            g_engineMessage = onnxEngine
                                  ? L"这个 ONNX 引擎不能加载 .bin 模型，请换一个 .onnx 模型"
                                  : L"主线引擎不能加载 .onnx 模型，请换一个 .bin 模型";
            g_engineChoice = EngineChoice::Off;
            return false;
        }
    }

    std::wstring error;
    if (!g_engineClient.start(enginePath, &error)) {
        g_engineMessage = error.empty() ? L"引擎启动失败" : error;
        g_engineChoice = EngineChoice::Off;
        return false;
    }
    g_enginePathUsed = enginePath;

    // A rejected command has to stop the start-up: otherwise the window would sit
    // on an empty analysis and the real cause would never be visible.
    std::wstring failure;
    const auto run = [&](const std::string& line, int timeoutMs = 8000) {
        if (!failure.empty()) return;
        std::string reply;
        if (!g_engineClient.command(line, &reply, timeoutMs)) {
            failure = L"引擎没有回应 " + widen(line);
        } else if (!reply.empty() && reply[0] == '?') {
            failure = L"引擎拒绝 " + widen(line) + L"：\n" + widen(reply.substr(1));
        }
    };
    run("boardsize 9");
    run(std::string("ruleset ") + rulesetName(g_ruleset));
    run("set_a " + formatAValue(g_aValue));
    if (g_engineChoice == EngineChoice::MctsNn) {
        // A 72 MB ONNX model plus a CUDA session can take longer than the ordinary
        // commands; loading it is still allowed to finish before the UI gives up.
        run("set_model " + g_nnModelPath, onnxEngine ? 30000 : 8000);
    }
    if (g_engineChoice == EngineChoice::Prob) {
        run(std::string("set_mode ") + probModeName(g_probMode));
    } else {
        run(std::string("set_engine ") + engineChoiceName(g_engineChoice));
        // The ONNX front end is already Auto by default; asking it again would reload
        // the 72 MB session for no change.  The mainline engine needs the explicit
        // request because its default may be CPU.
        if (!onnxEngine) run("set_backend auto");
    }
    if (probe.visitBudget) {
        run("set_visits " + std::to_string(g_analysisVisits));
    } else {
        run("set_time 650");
    }
    // Two optional facts, one probe: whether this binary can answer `report`
    // (publish its tree without searching), and, for a network engine, whether the
    // model it was told to load is really in it.
    std::string capabilities;
    if (failure.empty() && !g_engineClient.command("capabilities", &capabilities, 3000)) {
        failure = L"引擎没有回应 capabilities";
    }
    g_engineReports = failure.empty() && capabilities.find("report=1") != std::string::npos;
    // `ownership=1` means this engine knows `set_ownership` *and* the model it
    // loaded has the 3-class head; an older engine has no such field at all.
    g_engineOwnership = failure.empty() && capabilities.find("ownership=1") != std::string::npos;
    // A depth-first engine has no MCTS tree to draw.  The flag changes the panel,
    // the board overlays and the menu availability, not the search.
    g_engineSearchOnly =
        failure.empty() && capabilities.find("display=search") != std::string::npos;
    if (g_ownership == OwnershipMode::Predicted && (g_engineSearchOnly || !g_engineOwnership)) {
        // Predicted needs an engine that advertises set_ownership/set_hover and a
        // model with the ownership head.  A depth-first search has no such map; an
        // ONNX front end (or an old binary) does not even know the command and
        // answers "unknown command: set_hover".  Drop the mode instead of sending
        // commands the engine never advertised; such an engine also has no
        // per-number details, which was why every Ctrl hover went blank afterwards.
        g_ownership = OwnershipMode::Off;
        saveSettings();
    }
    if (g_engineSearchOnly || !g_engineOwnership) syncOwnershipMenu();
    if (failure.empty() && g_engineChoice == EngineChoice::MctsNn &&
        capabilities.find("model=1") == std::string::npos) {
        failure = L"引擎没有加载到模型：\n" + widen(g_nnModelPath);
    }
    if (!failure.empty()) {
        stopEngineProcess();
        g_engineChoice = EngineChoice::Off;
        g_engineMessage = failure;
        MessageBoxW(g_hwnd, failure.c_str(), L"引擎", MB_OK | MB_ICONERROR);
        return false;
    }
    // The preference outlives the process: re-arm it on the new one.  A hovered
    // candidate's map was computed by the model that just went away, and the new
    // engine has not been told which move the pointer is on.
    g_hoverOwnershipMaps.clear();
    g_hoverOwnershipMapsKey = 0;
    g_hoverReportId.clear();
    g_hoverAsked = Move{};
    g_hoverAskedKey = 0;
    if (g_engineOwnership && g_ownership == OwnershipMode::Predicted) {
        std::string reply;
        if (!g_engineClient.command("set_ownership 1", &reply, 3000) || reply.rfind("=", 0) != 0) {
            g_ownership = OwnershipMode::Off;
            saveSettings();
            syncOwnershipMenu();
        }
    }

    g_engineReady = true;
    g_engineMessage = L"引擎已就绪";
    syncEnginePosition();
    return true;
}

// ---------------------------------------------------------------------------
// AI vs AI: two engines, one game
//
// Each side gets its own process, so a model, a backend, and a tree are never
// shared between the two players.  The review engine is stopped for the length of
// the game and started again when it ends; that keeps two engines alive, not
// three, and its board is rebuilt from the record afterwards anyway.
// ---------------------------------------------------------------------------

// The program that can run this side: a .onnx model belongs to the ONNX front end
// and a .bin model to the mainline engine, exactly as in the review engine's own
// discovery.  The model-free route is the mainline engine's.
std::wstring enginePathForPlan(const SidePlan& plan) {
    if (plan.choice == EngineChoice::Prob) return chooseProbEnginePath();
    if (plan.choice == EngineChoice::MctsNn && !plan.model.empty()) {
        return enginePathForModel(plan.model);
    }
    if (!g_enginePath.empty()) {
        const EngineProbe pinned = probeEngine(g_enginePath);
        if (pinned.answered && pinned.engine != "numerith_onnx" &&
            pinned.engine != "shuyi_prob") {
            return g_enginePath;
        }
    }
    return chooseEnginePath();
}

// Starts one side, and leaves it on the right board with the right rules, A
// value, model and engine.  Every command is checked: a side that cannot be
// configured is an error the caller shows before a game is started with it.
bool startAiEngine(int index, const SidePlan& plan, std::wstring* error) {
    AiEngine& ai = g_ai[index];
    ai.client.stop();
    ai.ready = false;
    ai.choice = plan.choice;
    ai.model = plan.model;
    ai.probMode = plan.probMode;

    const std::wstring path = enginePathForPlan(plan);
    if (path.empty()) {
        *error = plan.choice == EngineChoice::Prob
                     ? L"找不到 shuyi_prob_engine.exe：把它放到程序旁边，或 引擎 → 选择引擎程序…"
                     : L"找不到可用的引擎：把 shuyi_engine.exe 放到程序旁边，或 引擎 → 选择引擎程序…";
        return false;
    }
    const EngineProbe probe = probeEngine(path);
    if (!probe.answered) {
        *error = L"这个程序没有回应 capabilities，看起来不是数弈引擎：\n" + path;
        return false;
    }
    if (probe.proto != std::to_string(kUiProtocolVersion)) {
        *error = L"引擎的协议版本是 " +
                 widen(probe.proto.empty() ? "?" : probe.proto) + L"，本界面需要 " +
                 std::to_wstring(kUiProtocolVersion) + L"。\n两者是独立程序，必须使用同一协议版本。";
        return false;
    }
    const bool onnxEngine = probe.engine == "numerith_onnx";
    if (plan.choice == EngineChoice::Prob && probe.engine != "shuyi_prob") {
        *error = L"这个程序不是传统引擎（capabilities 里没有 engine=shuyi_prob）：\n" + path;
        return false;
    }
    if (plan.choice == EngineChoice::MctsNn && isOnnxModelPath(plan.model) != onnxEngine) {
        *error = onnxEngine ? L"这个 ONNX 引擎不能加载 .bin 模型，请换一个 .onnx 模型"
                            : L"主线引擎不能加载 .onnx 模型，请换一个 .bin 模型";
        return false;
    }

    std::wstring failure;
    if (!ai.client.start(path, &failure)) {
        *error = failure.empty() ? L"引擎启动失败：" + path : failure;
        return false;
    }
    ai.path = path;

    // A rejected command has to stop the start-up: a silently half-configured
    // engine would fail on the first move instead of here.
    const auto run = [&](const std::string& line, int timeoutMs = 8000) {
        if (!failure.empty()) return;
        std::string reply;
        if (!ai.client.command(line, &reply, timeoutMs)) {
            failure = L"引擎没有回应 " + widen(line);
        } else if (!reply.empty() && reply[0] == '?') {
            failure = L"引擎拒绝 " + widen(line) + L"：\n" + widen(reply.substr(1));
        }
    };
    run("boardsize 9");
    run(std::string("ruleset ") + rulesetName(g_ruleset));
    run("set_a " + formatAValue(g_aValue));
    if (plan.choice == EngineChoice::MctsNn) {
        run("set_model " + plan.model, onnxEngine ? 30000 : 8000);
    }
    if (plan.choice == EngineChoice::Prob) {
        run(std::string("set_mode ") + probModeName(plan.probMode));
    } else {
        run(std::string("set_engine ") + engineChoiceName(plan.choice));
        if (!onnxEngine) run("set_backend auto");
    }
    // The budgets are the side's own; `genmove` with no visit limit falls back to
    // the clock, `analyze` with no limit is stopped from here.
    run("set_visits " + std::to_string(std::max(1, plan.visits)));
    run("set_time " + std::to_string(std::max(1, plan.timeMs)));
    // An AI-vs-AI game keeps its numbers on screen, so the ownership wash is part
    // of what the window shows there too.  Only when this side's engine has it:
    // an old binary would reject the command and fail the whole start-up.
    if (g_ownership == OwnershipMode::Predicted && probe.ownershipCommand) run("set_ownership 1");
    run("clear_board");
    if (!failure.empty()) {
        ai.client.stop();
        ai.ready = false;
        *error = failure;
        return false;
    }
    ai.ready = true;
    ai.searchOnly = probe.display == "search";
    return true;
}

void stopAiEngines() {
    for (AiEngine& ai : g_ai) {
        ai.client.stop();
        ai.ready = false;
        ai.choice = EngineChoice::Off;
        ai.model.clear();
        ai.probMode = ProbMode::V5;
        ai.path.clear();
        ai.searchOnly = false;
    }
    g_gameDeadline = 0;
    g_gameStopPending = false;
    if (g_searchSlot != 0) g_searchSlot = 0;
}

// The board the two engines share: every move of the game so far, in order.  The
// record is the source of truth, so both sides see the same position the window
// does -- a game continued from a position on screen starts from that line.
void syncAiBoards() {
    for (int i = 0; i < 2; ++i) {
        if (!g_ai[i].ready) continue;
        g_ai[i].client.send("stop");
        g_ai[i].client.send("clear_board");
    }
    ++g_analysisRun;
    for (int id : g_record.line(g_record.current())) {
        const int ply = g_record.depth(id) - 1;
        const char* side = (ply % 2 == 0) ? "red" : "black";
        const Move move = g_record.node(id).move;
        const std::string line =
            std::string("play ") + side + " " +
            (isPass(move) ? std::string("pass")
                          : squareName(move.cell) + " " +
                                std::to_string(static_cast<int>(move.number)));
        for (int i = 0; i < 2; ++i) {
            if (g_ai[i].ready) g_ai[i].client.send(line);
        }
    }
}

// The move the search is recommending.  `best` is the engine's own answer; the
// ranked cells are what the panel's first row shows, so falling back to them keeps
// "the move the numbers point at" and "the move that gets played" the same thing
// even in a snapshot that arrived without a `best` field.
Move analysisChoice() {
    const EngineAnalysisView& view = currentAnalysis();
    if (!view.valid) return Move{};
    // The ranked order is the one the panel shows, and its first row is the engine's
    // own pick (see rankAnalysisCells).  `best` used to come first, which let a
    // stored analysis from an older ranking rule play a solved loss: the row and the
    // move have to be the same choice.
    for (int cell : rankAnalysisCells(view, g_position)) {
        if (!view.hasCell[cell]) continue;
        const Move move = view.cells[cell].move;
        if (move.valid() && g_position.isLegal(move)) return move;
    }
    if (view.best.valid() && g_position.isLegal(view.best)) return view.best;
    return Move{};
}

// The search for this side is over: play what it concluded, then let the other
// side think.  A side with nothing to play ends the game rather than stalling it.
void aiGamePlayBest() {
    g_thinking = false;
    g_analysisOn = false;
    g_gameDeadline = 0;
    if (!aiGameRunning()) return;
    if (g_position.gameOver()) {
        endGame(GameEnd::Stones);
        return;
    }
    Move move = analysisChoice();
    if (!move.valid() && g_position.mustPass()) move = Move(kPassCell, kPassNumber);
    if (!move.valid()) {
        g_engineMessage = L"这一侧没有给出可走的着法";
        g_game.note = L"没有着法";
        endGame(GameEnd::Abandon);
        return;
    }
    recordMove(move, g_position.sideToMove());
}

// One machine move: ask the side to move for its search, with that side's budget.
// Analysis mode streams the numbers to the panel and plays the move they point at
// when the budget is spent; genmove asks for the move alone and publishes nothing.
void aiGameStep() {
    if (!aiGameRunning() || g_thinking || g_enginePending) return;
    if (g_position.gameOver()) {
        endGame(GameEnd::Stones);
        return;
    }
    const Player side = g_position.sideToMove();
    const int slot = slotForSide(side);
    const SidePlan& plan = planForSide(side);
    if (!g_ai[slot - 1].ready) {
        g_engineMessage = L"这一侧的引擎没有准备好";
        endGame(GameEnd::Abandon);
        return;
    }
    const std::string turn = side == Player::Red ? "red" : "black";
    const int visits = plan.budget == SideBudget::Visits ? std::max(1, plan.visits) : 0;

    g_searchSlot = slot;
    g_analysisNode = g_record.current();
    g_analysisId = std::to_string(++g_commandId);
    g_analysisFinished = false;
    g_silentAnalysis = false;
    g_snapshot = false;
    g_thinking = true;
    g_engineMessage = side == Player::Red ? L"红方思考中…" : L"黑方思考中…";
    sendTo(slot, "stop");

    if (g_game.analysisMode) {
        g_analysisOn = true;
        g_gameStopPending = false;
        // An analysis with no visit limit is not stopped by the engine's clock, so
        // a time budget means: search until the deadline, then stop it here.
        g_gameDeadline = plan.budget == SideBudget::TimeMs ? GetTickCount() + std::max(50, plan.timeMs)
                                                         : 0;
        sendTo(slot, g_analysisId + " analyze " + turn + " " + std::to_string(visits));
    } else {
        // genmove: the engine answers with a move and the window keeps no numbers.
        g_analysisOn = false;
        g_analysisNode = -1;
        g_gameDeadline = 0;
        g_enginePending = true;
        g_pendingReplyId = g_analysisId;
        if (plan.budget == SideBudget::TimeMs) {
            sendTo(slot, "set_time " + std::to_string(std::max(50, plan.timeMs)));
        }
        sendTo(slot, g_pendingReplyId + " genmove " + turn + " " + std::to_string(visits));
    }
    refresh(true);
}

// ---------------------------------------------------------------- settings ---
HWND g_settingsWnd = nullptr;
HWND g_settingsAnalysisEdit = nullptr;
HWND g_settingsPlayEdit = nullptr;
HWND g_settingsAValueEdit = nullptr;

void closeSettings(bool apply) {
    if (!g_settingsWnd) return;
    if (apply) {
        wchar_t buffer[32]{};
        const auto readInt = [&](HWND edit, int fallback, int low, int high) {
            if (!edit) return fallback;
            GetWindowTextW(edit, buffer, 32);
            wchar_t* end = nullptr;
            const long value = std::wcstol(buffer, &end, 10);
            if (end == buffer) return fallback;
            return static_cast<int>(std::clamp<long>(value, low, high));
        };
        const auto readA = [&](HWND edit, double fallback) {
            if (!edit) return fallback;
            GetWindowTextW(edit, buffer, 32);
            wchar_t* end = nullptr;
            const double value = std::wcstod(buffer, &end);
            if (end == buffer || *end != L'\0' || !std::isfinite(value)) return fallback;
            return normalizeAValue(value);
        };
        g_analysisVisits = readInt(g_settingsAnalysisEdit, g_analysisVisits, 0, 50000000);
        g_playVisits = readInt(g_settingsPlayEdit, g_playVisits, 1, 50000000);
        const double aValue = readA(g_settingsAValueEdit, g_aValue);
        if (g_engineClient.running()) sendEngine("set_visits " + std::to_string(g_analysisVisits));
        if (aValue != g_aValue) setAValue(aValue);
        else saveSettings();
    }
    EnableWindow(g_hwnd, TRUE);
    DestroyWindow(g_settingsWnd);
    g_settingsWnd = nullptr;
    g_settingsAnalysisEdit = g_settingsPlayEdit = g_settingsAValueEdit = nullptr;
    SetForegroundWindow(g_hwnd);
    refresh();
}

LRESULT CALLBACK settingsProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam) {
    switch (message) {
    case WM_ERASEBKGND: {
        RECT client{};
        GetClientRect(hwnd, &client);
        fillRectColor(reinterpret_cast<HDC>(wParam), client, kPanel);
        return 1;
    }
    case WM_COMMAND:
        if (LOWORD(wParam) == ID_SETTINGS_OK) {
            closeSettings(true);
            return 0;
        }
        if (LOWORD(wParam) == ID_SETTINGS_CANCEL || LOWORD(wParam) == IDCANCEL) {
            closeSettings(false);
            return 0;
        }
        return 0;
    case WM_CLOSE:
        closeSettings(false);
        return 0;
    default:
        break;
    }
    return DefWindowProcW(hwnd, message, wParam, lParam);
}

void openSettings() {
    if (g_settingsWnd) {
        SetForegroundWindow(g_settingsWnd);
        return;
    }
    RECT main{};
    GetWindowRect(g_hwnd, &main);
    const int width = scale(420);
    const int height = scale(210);
    const int x = main.left + ((main.right - main.left) - width) / 2;
    const int y = main.top + ((main.bottom - main.top) - height) / 2;
    g_settingsWnd = CreateWindowExW(WS_EX_DLGMODALFRAME, kSettingsClass, L"设置",
                                    WS_POPUP | WS_CAPTION | WS_SYSMENU, x, y, width, height, g_hwnd,
                                    nullptr, g_instance, nullptr);
    if (!g_settingsWnd) return;

    const auto label = [&](const wchar_t* text, int top) {
        CreateWindowExW(0, L"STATIC", text, WS_CHILD | WS_VISIBLE | SS_LEFT, scale(16), top,
                        scale(170), scale(20), g_settingsWnd, nullptr, g_instance, nullptr);
    };
    const auto editText = [&](int top, const std::wstring& text) {
        HWND box = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", text.c_str(),
                                   WS_CHILD | WS_VISIBLE | WS_TABSTOP | ES_AUTOHSCROLL, scale(196),
                                   top - scale(2), scale(150), scale(24), g_settingsWnd, nullptr,
                                   g_instance, nullptr);
        SendMessageW(box, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
        return box;
    };
    const auto edit = [&](int top, int value) {
        wchar_t text[24]{};
        std::swprintf(text, 24, L"%d", value);
        return editText(top, text);
    };

    const int rowHeight = scale(34);
    int top = scale(20);
    label(L"分析访问上限（0 = 不限）", top);
    g_settingsAnalysisEdit = edit(top, g_analysisVisits);
    top += rowHeight;
    label(L"对局每步预算（默认）", top);
    g_settingsPlayEdit = edit(top, g_playVisits);
    top += rowHeight;
    label(L"A值（步长 0.5）", top);
    g_settingsAValueEdit = editText(top, formatAValueW(g_aValue));

    const int buttonTop = height - scale(52);
    HWND ok = CreateWindowExW(0, L"BUTTON", L"确定",
                              WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_DEFPUSHBUTTON, scale(196),
                              buttonTop, scale(72), scale(28), g_settingsWnd,
                              reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_SETTINGS_OK)),
                              g_instance, nullptr);
    HWND cancel = CreateWindowExW(0, L"BUTTON", L"取消", WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                                  scale(274), buttonTop, scale(72), scale(28), g_settingsWnd,
                                  reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_SETTINGS_CANCEL)),
                                  g_instance, nullptr);
    for (HWND child : {ok, cancel}) {
        SendMessageW(child, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
    }
    for (HWND child : {g_settingsAnalysisEdit, g_settingsPlayEdit, g_settingsAValueEdit}) {
        SendMessageW(child, EM_SETSEL, 0, -1);
    }

    EnableWindow(g_hwnd, FALSE);
    ShowWindow(g_settingsWnd, SW_SHOW);
    SetForegroundWindow(g_settingsWnd);
    SetFocus(g_settingsAnalysisEdit);
}

// 选择引擎程序…: a plain file dialog.  Any program that speaks the protocol is
// acceptable -- it does not have to be built from this repository.
void pickEngineProgram() {
    wchar_t file[MAX_PATH * 2]{};
    if (!g_enginePathUsed.empty()) wcsncpy(file, g_enginePathUsed.c_str(), MAX_PATH * 2 - 1);
    std::wstring filter;
    filter += L"引擎程序 (*.exe)";
    filter.push_back(0);
    filter += L"*.exe";
    filter.push_back(0);
    filter += L"所有程序 (*.*)";
    filter.push_back(0);
    filter += L"*.*";
    filter.push_back(0);
    filter.push_back(0);

    OPENFILENAMEW dialog{};
    dialog.lStructSize = sizeof(dialog);
    dialog.hwndOwner = g_hwnd;
    dialog.lpstrFilter = filter.c_str();
    dialog.lpstrFile = file;
    dialog.nMaxFile = MAX_PATH * 2;
    dialog.lpstrTitle = L"选择引擎程序";
    dialog.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetOpenFileNameW(&dialog)) return;

    const std::wstring chosen(file);
    const EngineProbe probe = probeEngine(chosen);
    if (!checkProtocol(probe, chosen)) return;
    g_enginePath = chosen;
    // A pinned program is not allowed to receive a model it cannot load.  Drop a
    // model of the other format; the restart below then picks the default for this
    // engine (and reports it if there is none).
    if (!g_nnModelPath.empty() &&
        isOnnxPath(g_nnModelPath) != (probe.engine == "numerith_onnx")) {
        g_nnModelPath.clear();
    }
    saveSettings();
    if (g_engineChoice != EngineChoice::Off) {
        const EngineChoice keep = g_engineChoice;
        g_engineChoice = EngineChoice::Off;
        setEngineChoice(keep);
    } else {
        refresh(true);
    }
}

void useAutoEngine() {
    g_enginePath.clear();
    saveSettings();
    if (g_engineChoice != EngineChoice::Off) {
        const EngineChoice keep = g_engineChoice;
        g_engineChoice = EngineChoice::Off;
        setEngineChoice(keep);
    } else {
        refresh(true);
    }
}

void showEngineInfo() {
    std::wstring text = L"引擎程序：" + (g_enginePathUsed.empty() ? std::wstring(L"（未启动）")
                                                                 : g_enginePathUsed);
    text += L"\n\n设置：";
    text += g_enginePath.empty() ? L"自动探测" : (L"手动指定（" + settingsFilePath() + L"）");
    if (!g_enginePathUsed.empty()) {
        const EngineProbe probe = probeEngine(g_enginePathUsed);
        text += L"\n\n协议版本：" + (probe.proto.empty() ? std::wstring(L"未知（旧引擎）")
                                                        : widen(probe.proto));
        text += L"\n推理后端：" + (probe.backend == "cuda" ? std::wstring(L"CUDA")
                                                          : std::wstring(L"CPU"));
        if (probe.modes.find("v0") != std::string::npos) {
            text += L"\n传统引擎模式：" + probModeLabel(g_probMode);
        }
    }
    text += L"\n\n模型：" + (g_nnModelPath.empty() ? std::wstring(L"（未设置）")
                                                    : fileNameOf(g_nnModelPath));
    MessageBoxW(g_hwnd, text.c_str(), L"引擎信息", MB_OK | MB_ICONINFORMATION);
}

void setEngineChoice(EngineChoice choice) {
    // Swapping the engine takes the tree the run is working with.
    stopAutoAnalysis();
    g_analysisOn = false;
    stopEngineProcess();
    g_engineChoice = choice;
    if (g_engineChoice != EngineChoice::Off) {
        if (!startEngineProcess()) {
            MessageBoxW(g_hwnd, g_engineMessage.c_str(), L"引擎", MB_OK | MB_ICONWARNING);
        }
    }
    syncEngineChecks();
    syncOwnershipMenu();
    refresh();
}

// The traditional engine's mode.  It is a property of the process (the evaluator
// is built from it), so a running one is rebuilt rather than told to change under
// a search that is already using the old weights.
void setProbMode(ProbMode mode) {
    if (g_probMode == mode && g_engineChoice == EngineChoice::Prob) {
        syncEngineChecks();
        return;
    }
    g_probMode = mode;
    saveSettings();
    // Choosing a traditional mode is choosing that engine: the mode has no
    // meaning to MCTS, and leaving the old process alive would show the old
    // engine under a new menu check.
    setEngineChoice(EngineChoice::Prob);
}

void handleEngineLine(int slot, const std::string& raw) {
    // Only the engine that is searching now may speak: an answer from the side
    // that just moved is about a position the window has already left.
    if (slot != g_searchSlot) return;
    std::string line = raw;
    std::string commandId;
    const std::size_t space = line.find(' ');
    if (space != std::string::npos && space <= 9) {
        bool numeric = true;
        for (std::size_t i = 0; i < space; ++i) {
            if (line[i] < '0' || line[i] > '9') {
                numeric = false;
                break;
            }
        }
        if (numeric) {
            commandId = line.substr(0, space);
            line = line.substr(space + 1);
        }
    }
    if (line.rfind("info ", 0) == 0) {
        if (!commandId.empty() && commandId == g_hoverReportId) {
            // The background report asked for the hovered mark's ownership map.
            // It only updates the cache: the analysis already on screen describes
            // this same position and stays exactly what it is.
            EngineAnalysisView view;
            std::string error;
            if (parseAnalysis(line.substr(5), view, &error)) noteHoverOwnership(view);
            return;
        }
        // Only the search that is running now may write to the node on screen: a
        // line from the previous one is a number about another position.  A game's
        // silent analysis writes too -- its numbers are kept, just not drawn.
        const std::string& running = g_enginePending ? g_pendingReplyId : g_analysisId;
        if ((g_analysisOn || g_analysisStopping || g_enginePending || g_silentAnalysis ||
             g_snapshot) &&
            g_analysisNode >= 0 && commandId == running) {
            applyEngineAnalysis(g_analysisNode, line.substr(5), commandId);
            // Who is thinking is the one thing the panel cannot read off the
            // analysis of a position both sides could have produced.
            if (aiGameRunning()) {
                g_engineMessage = g_position.sideToMove() == Player::Red ? L"红方思考中…"
                                                                       : L"黑方思考中…";
            }
            // 一选分析量: the point is done when the first candidate itself has the
            // visits asked for, which is not the root total.
            if (g_auto.active && g_auto.budget == AutoBudget::TopVisits && !g_auto.stopPending &&
                commandId == g_analysisId &&
                autoTopVisits(currentAnalysis()) >= g_auto.topVisits) {
                g_auto.stopPending = true;
                sendEngine("stop");
            }
        }
        return;
    }
    if (line.rfind("= done", 0) == 0) {
        // An AI game's move was one search: its budget is spent, so the position
        // has its analysis and the move that analysis recommends is the move.
        if (aiGameRunning()) {
            if (commandId != g_analysisId) return;
            aiGamePlayBest();
            return;
        }
        // The analysis ran out of budget on its own.  The numbers stay on screen
        // and the tree stays in the engine, so Space can extend it.  A budget that
        // ends late belongs to a search that is no longer the one on screen
        // (g_analysisId is cleared when the position moves): ignore it, or it would
        // pause -- or "finish" -- the search that replaced it.
        if (g_analysisId.empty() || commandId != g_analysisId) return;
        g_analysisStopping = false;
        if (g_snapshot) {
            // A snapshot request has said what it had to say; the pause it was made
            // from stays a pause.
            g_snapshot = false;
            refresh();
            return;
        }
        if (g_auto.active) {
            autoAnalysisAdvance();
            return;
        }
        // A human game's analysis-mode move: the numbers are final, so the move
        // they point at is played and the turn passes.
        if (g_thinking && g_game.kind == GameKind::HumanVsAi &&
            g_game.phase == GamePhase::Playing) {
            humanGamePlayBest();
            return;
        }
        g_analysisOn = false;
        g_analysisFinished = true;
        if (g_silentAnalysis) {
            // A game's background search says nothing and leaves no state behind:
            // the user is playing, not studying.
            g_silentAnalysis = false;
            return;
        }
        g_engineMessage = L"已达访问上限";
        refresh();
        return;
    }
    if (line.rfind("= stopped", 0) == 0) {
        // A time budget in an analysis-mode move is a stop sent from here (the
        // engine only bounds a search by the clock in `genmove`), so the reply is
        // the moment the numbers are final and the move can be played.
        if (g_gameStopPending) {
            g_gameStopPending = false;
            if (commandId == g_analysisId) {
                if (aiGameRunning()) aiGamePlayBest();
                else if (g_thinking && g_game.kind == GameKind::HumanVsAi &&
                         g_game.phase == GamePhase::Playing) humanGamePlayBest();
            }
            return;
        }
        // 自动分析 stops its own time budget the same way.
        if (g_auto.active && g_auto.stopPending && commandId == g_analysisId) {
            g_auto.stopPending = false;
            autoAnalysisAdvance();
        }
        // The stop sent by Space: its final `info` has already been accepted
        // (that is why this reply exists), so this only ends the draining state.
        if (g_analysisStopping && commandId == g_analysisId) {
            g_analysisStopping = false;
            refresh();
        }
        return;
    }
    if (!line.empty() && line[0] == '?') {
        // A refused hover is the answer itself: the cell keeps the position's map
        // and the request is not repeated.  It is not an error to show -- the
        // pointer drifting over a mark must not paint the status line red.
        if (!commandId.empty() && commandId == g_hoverReportId) {
            g_hoverReportId.clear();
            return;
        }
        // A refusal about a command the window has already replaced is not news: a
        // wheel scroll sends `analyze` and the next notch stops it, and by the time
        // the answer is read the record has moved on.  Only the search that is
        // current may put an error on screen -- otherwise stepping through a record
        // flashed "engine error" for something the next step had already fixed.
        if (!commandId.empty() && commandId != g_analysisId && commandId != g_pendingReplyId) {
            return;
        }
        const bool wasPending = g_enginePending;
        // Name the command that was refused, not the last one written: with the id it
        // carries this is exact, and without one (`play` is untagged) the last line is
        // the one the engine must have answered.
        std::string refused = g_lastEngineCommand;
        const auto known = g_commandLabels.find(commandId);
        if (!commandId.empty() && known != g_commandLabels.end()) refused = known->second;
        g_engineMessage = L"引擎错误（" + widen(commandLabel(refused)) + L"）：" +
                          widen(line.substr(1));
        g_enginePending = false;
        g_pendingReplyId.clear();
        g_thinking = false;
        // An AI game cannot carry on without the side that refused: leave the
        // record as it stands rather than sit on a position nobody will move.
        if (aiGameRunning()) {
            g_game.note = L"引擎错误";
            endGame(GameEnd::Abandon);
            return;
        }
        if (wasPending) refresh();
        return;
    }
    if (line.rfind("= ", 0) != 0) return;
    const std::string payload = line.substr(2);
    // The hover report's answer (its map) arrived on its `info` line; this is its
    // receipt.  The id is done -- nothing was waiting on it.
    if (!commandId.empty() && commandId == g_hoverReportId) {
        g_hoverReportId.clear();
        return;
    }
    if (!g_enginePending) return;
    // An empty payload is an acknowledgement of some earlier command, and a
    // different id belongs to another command: neither is the move we await.
    if (payload.empty()) return;
    if (!g_pendingReplyId.empty() && commandId != g_pendingReplyId) return;
    if (payload == "pass") {
        g_enginePending = false;
        g_pendingReplyId.clear();
        g_engineMessage = L"引擎过手";
        g_thinking = false;
        recordMove(Move(kPassCell, kPassNumber), g_position.sideToMove());
        refresh();
        if (aiToMove()) maybeAiMove();
        return;
    }
    std::istringstream input(payload);
    std::string vertex;
    int number = 0;
    input >> vertex >> number;
    int cell = 0;
    if (!parseSquare(vertex, cell) || number < 1 || number > 9) {
        g_enginePending = false;
        g_pendingReplyId.clear();
        g_engineMessage = L"引擎返回了无法识别的着法：" + widen(payload);
        refresh();
        return;
    }
    const Move move(cell, number);
    if (!g_position.isLegal(move)) {
        g_enginePending = false;
        g_pendingReplyId.clear();
        g_engineMessage = L"引擎返回非法着法：" + widen(payload);
        refresh();
        return;
    }
    g_enginePending = false;
    g_pendingReplyId.clear();
    g_thinking = false;
    recordMove(move, g_position.sideToMove());
    g_engineMessage = L"引擎已落子";
    refresh();
    // A forced pass can hand the turn straight back: the engine moves again.
    if (aiToMove()) maybeAiMove();
}

void drainEngineLines() {
    for (const std::string& line : g_engineClient.drain()) handleEngineLine(0, line);
    for (int i = 0; i < 2; ++i) {
        for (const std::string& line : g_ai[i].client.drain()) handleEngineLine(i + 1, line);
    }
}

void syncRulesetChecks() {
    if (!g_rulesetMenu) return;
    int id = ID_RULESET_CLASSIC;
    if (g_ruleset == Ruleset::NoPass) id = ID_RULESET_NOPASS;
    else if (g_ruleset == Ruleset::Blocking) id = ID_RULESET_BLOCKING;
    CheckMenuRadioItem(g_rulesetMenu, ID_RULESET_CLASSIC, ID_RULESET_NOPASS, id, MF_BYCOMMAND);
}

// Switching the rule set is only legal before the first stone: the two games have
// incompatible move generators and incompatible value heads.
bool setRuleset(Ruleset ruleset) {
    if (ruleset == g_ruleset) return true;
    // Another rule set is another game: the run's list of positions is not one.
    stopAutoAnalysis();
    if (g_game.phase == GamePhase::Playing) {
        MessageBoxW(g_hwnd, L"对局进行中：先 对局 → 结束对局，再换规则。",
                    L"切换规则", MB_OK | MB_ICONINFORMATION);
        syncRulesetChecks();
        return false;
    }
    if (g_position.stones() > 0) {
        MessageBoxW(g_hwnd, L"换规则需要先开新局（规则不能在一盘棋中途切换）。",
                    L"切换规则", MB_OK | MB_ICONINFORMATION);
        syncRulesetChecks();
        return false;
    }
    g_ruleset = ruleset;
    rebuildPosition();
    if (g_engineChoice != EngineChoice::Off) {
        g_analysisOn = false;
        stopEngineProcess();
        if (!startEngineProcess()) {
            MessageBoxW(g_hwnd, g_engineMessage.c_str(), L"引擎", MB_OK | MB_ICONWARNING);
        }
    }
    syncRulesetChecks();
    refresh(true);
    return true;
}

void syncEngineChecks() {
    if (!g_engineMenu) return;
    CheckMenuItem(g_engineMenu, ID_ENGINE_OFF,
                  MF_BYCOMMAND | (g_engineChoice == EngineChoice::Off ? MF_CHECKED : MF_UNCHECKED));
    CheckMenuItem(g_engineMenu, ID_ENGINE_MCTS,
                  MF_BYCOMMAND | (g_engineChoice == EngineChoice::Mcts ? MF_CHECKED : MF_UNCHECKED));
    if (g_modelMenuPosition >= 0) {
        CheckMenuItem(g_engineMenu, static_cast<UINT>(g_modelMenuPosition),
                      MF_BYPOSITION |
                          (g_engineChoice == EngineChoice::MctsNn ? MF_CHECKED : MF_UNCHECKED));
    }
    if (g_probMenuPosition >= 0) {
        CheckMenuItem(g_engineMenu, static_cast<UINT>(g_probMenuPosition),
                      MF_BYPOSITION |
                          (g_engineChoice == EngineChoice::Prob ? MF_CHECKED : MF_UNCHECKED));
    }
    if (g_probMenu) {
        int probId = ID_PROB_V4;
        if (g_probMode == ProbMode::V0) probId = ID_PROB_V0;
        else if (g_probMode == ProbMode::V4E) probId = ID_PROB_V4E;
        else if (g_probMode == ProbMode::V5) probId = ID_PROB_V5;
        CheckMenuRadioItem(g_probMenu, ID_PROB_V0, ID_PROB_V5, probId, MF_BYCOMMAND);
    }
    syncModelChecks();
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------
struct Layout {
    RECT client{};
    RECT left{};     // the analysis panel; empty during a game
    RECT board{};
    RECT right{};  // the record tree
    RECT bottom{}; // A value and the pieces in hand
    int cell = 60;
    bool analysisPanel = true;
};

Layout computeLayout(HWND hwnd) {
    Layout result;
    GetClientRect(hwnd, &result.client);
    const int margin = scale(16);
    const int gap = scale(14);
    const int barHeight = scale(64);
    const int coord = scale(24);
    const int top = margin;
    const int bottom = result.client.bottom - barHeight - scale(8);
    const int slotHeight = bottom - top;

    // During a game against the engine the analysis panel is not drawn at all: the
    // board and the record get the room back, and there is no panel to read the
    // engine's numbers off while it is the opponent.  A game between two engines
    // has nobody to advise, so its numbers stay.
    result.analysisPanel = showsAnalysisNow();
    const int leftMin = result.analysisPanel ? scale(292) : 0;
    const int rightMin = scale(246);
    // A panel has no use beyond a certain width -- these hold at full screen and
    // are where the extra room goes after that.
    const int leftMax = scale(560);
    const int rightMax = scale(460);

    // The board takes what the height allows first; the panels then take the width
    // the board does not need.  Both used to be fixed, so a maximised window kept
    // a band of empty background on either side of the board.
    result.bottom = {0, result.client.bottom - barHeight, result.client.right, result.client.bottom};

    const int widthForMinPanels =
        result.client.right - 2 * margin - 2 * gap - leftMin - rightMin;
    const int cellByWidth = (widthForMinPanels - 2 * coord) / 9;
    const int cellByHeight = (slotHeight - 2 * coord) / 9;
    int cell = std::clamp(std::min(cellByWidth, cellByHeight), scale(26), scale(72));

    const int boardWidth = cell * 9 + 2 * coord;
    const int spare = result.client.right - 2 * margin - 2 * gap - boardWidth;
    int leftWidth = result.analysisPanel
                        ? std::clamp(spare * 55 / 100, leftMin, leftMax)
                        : 0;
    int rightWidth = std::clamp(spare - leftWidth, rightMin, rightMax);
    // A clamp can leave the two panels wider than the spare room; the minimum cell
    // size is the floor, so this cannot recurse -- it can only give back pixels.
    const int slotWidth = result.client.right - 2 * margin - 2 * gap - leftWidth - rightWidth;
    if (slotWidth < boardWidth) {
        const int shortfall = boardWidth - slotWidth;
        const int giveLeft = std::min(shortfall / 2, std::max(0, leftWidth - leftMin));
        leftWidth -= giveLeft;
        rightWidth -= shortfall - giveLeft;
    }

    result.left = {margin, top, margin + leftWidth, bottom};
    result.right = {result.client.right - margin - rightWidth, top,
                    result.client.right - margin, bottom};

    const int slotLeft = result.analysisPanel ? result.left.right + gap : margin;
    const int slot = result.right.left - gap - slotLeft;
    cell = std::clamp(std::min(cell, (slot - 2 * coord) / 9), scale(26), scale(72));
    const int size = cell * 9;
    const int boardLeft = slotLeft + (slot - size) / 2;
    const int boardTop = top + (slotHeight - size) / 2;
    result.board = {boardLeft, boardTop, boardLeft + size, boardTop + size};
    result.cell = cell;
    return result;
}

struct Chrome {
    RECT aMinus{};
    RECT aPlus{};
    RECT chips[2][9];  // [red, black][1..9]
};

Chrome computeChrome(const Layout& layout) {
    Chrome chrome;
    // Bottom bar: A value on the left, then the two rows of pieces.
    const int barTop = layout.bottom.top;
    const int aRow = barTop + scale(21);
    chrome.aMinus = {scale(96), aRow, scale(118), aRow + scale(21)};
    chrome.aPlus = {scale(122), aRow, scale(144), aRow + scale(21)};
    int cursor = scale(168);
    const int labelWidth = scale(20);
    const int chipWidth = scale(30);
    const int chipGap = scale(2);
    const int rowTop = barTop + scale(11);
    for (int side = 0; side < 2; ++side) {
        const int row = rowTop + side * scale(24);
        const int first = cursor + labelWidth;
        for (int n = 0; n < 9; ++n) {
            chrome.chips[side][n] = {first + n * (chipWidth + chipGap), row,
                                     first + n * (chipWidth + chipGap) + chipWidth,
                                     row + scale(21)};
        }
    }
    return chrome;
}

bool contains(const RECT& rect, POINT point) {
    return point.x >= rect.left && point.x < rect.right && point.y >= rect.top &&
           point.y < rect.bottom;
}

// The record tree's geometry, shared by the drawing and the hit test.
//
// It is laid out like a score sheet, not like a wide diagram: one row per move,
// the trunk continuing straight down and the other moves at a fork listed indented
// right under the position they fork from.  A 54-move game has 54 columns if you
// put the plies on the x axis, and this panel is 246 px wide -- a column tree
// showed five moves and hid the rest.  Vertically there is room to scroll.
struct TreeCell {
    int node = 0;
    RECT box{};
    int level = 0;       // how deep the variation nesting is, for the indent
    bool variation = false;
};
struct TreeLayout {
    std::vector<TreeCell> cells;
    int rowHeight = 19;
    int contentHeight = 0;
};

TreeLayout computeTreeLayout(const Layout& layout, int scroll) {
    TreeLayout tree;
    tree.rowHeight = scale(20);
    const int left = layout.right.left + scale(10);
    const int width = (layout.right.right - layout.right.left) - scale(20);
    const int top = layout.right.top + scale(34);
    const int indent = scale(12);
    int row = 0;
    const auto emit = [&](int id, int level, bool variation) {
        TreeCell cell;
        cell.node = id;
        cell.level = level;
        cell.variation = variation;
        const int x = left + level * indent;
        const int y = top + row * tree.rowHeight - scroll;
        cell.box = {x, y, x + width - level * indent, y + tree.rowHeight - scale(2)};
        tree.cells.push_back(cell);
        ++row;
    };
    // The alternatives come first, indented, and the move that was actually played
    // follows them:
    //
    //   23
    //    ⌞24    another move after 23
    //   24      the move that was played
    //
    // The trunk used to be written first, which put the elbow under the trunk row:
    // the alternative then read as if it hung off 24 instead of off 23.
    std::function<void(int, int)> walkRest = [&](int id, int level) {
        const auto& children = g_record.childrenOf(id);
        if (children.empty()) return;
        for (std::size_t i = 1; i < children.size(); ++i) {
            emit(children[i], level + 1, true);
            walkRest(children[i], level + 1);
        }
        emit(children.front(), level, false);
        walkRest(children.front(), level);
    };
    emit(g_record.root(), 0, false);
    walkRest(g_record.root(), 0);
    tree.contentHeight = row * tree.rowHeight;
    return tree;
}

// Where the tree has to be scrolled so `id` is visible.
int treeScrollFor(int id) {
    Layout layout = computeLayout(g_hwnd);
    const TreeLayout tree = computeTreeLayout(layout, 0);
    const int visibleTop = layout.right.top + scale(34);
    const int visibleHeight = layout.right.bottom - visibleTop;
    for (const TreeCell& cell : tree.cells) {
        if (cell.node != id) continue;
        const int nodeTop = cell.box.top - layout.right.top - scale(34);
        if (nodeTop < g_treeScroll) return nodeTop;
        if (nodeTop + tree.rowHeight > g_treeScroll + visibleHeight - tree.rowHeight) {
            return std::max(0, nodeTop - visibleHeight + 3 * tree.rowHeight);
        }
        return g_treeScroll;
    }
    return g_treeScroll;
}

// ---------------------------------------------------------------------------
// Board drawing
// ---------------------------------------------------------------------------
void drawStone(HDC dc, int cx, int cy, int radius, bool red, int number, bool ghost = false) {
    COLORREF fill = red ? kRed : kBlack;
    COLORREF border = red ? RGB(122, 24, 26) : RGB(8, 9, 12);
    COLORREF text = RGB(255, 245, 232);
    if (ghost) {
        fill = red ? RGB(219, 156, 139) : RGB(124, 127, 136);
        border = kBoardLine;
        text = RGB(248, 242, 228);
    }
    const RECT body{cx - radius, cy - radius, cx + radius, cy + radius};
    const int corner = std::max(2, radius / 4);
    roundRect(dc, body, corner, fill, border, std::max(1, scale(2)));
    drawTextAt(dc, std::to_wstring(number), cx - radius, cy - radius, radius * 2, radius * 2,
               g_fontPiece, text);
}

// One mark per analysed move, drawn with the same square footprint as a piece.
//
//   row 1  win rate
//   row 2  visits, abbreviated to at most four characters
//   row 3  expected terminal score
//
// Colour is relative to the best move, not absolute.  Marks more than 20 points
// behind, or with under 5% of the best move's visits, are not drawn at all --
// except a solved one, which is a fact and is always drawn.
// On a converged opening search every one of the ~40 legal placements comes back
// at ~40%, and drawing all of them turns the board into a wall of numbers.  Six
// marks always, then only moves that are close to the best and were really
// searched: the board should answer "what are the candidates", not "what did the
// engine touch".
constexpr double kMarkWinRateWindow = 0.10;

// A move that gained this much is marked as a find (blue) rather than as a good
// move (green): five points of win rate, or five points of margin when the rate
// barely moved.
constexpr double kFindWinRate = 0.05;
constexpr double kFindScore = 5.0;

// The two ends of the verdict ramp, plus the colour between them.  The same red and
// green are what the board marks mix, so a row and a mark that say "this much"
// twice say it in the same colours.
constexpr COLORREF kMarkRed = RGB(214, 92, 82);
constexpr COLORREF kMarkGreen = RGB(96, 186, 118);
constexpr COLORREF kMarkPurple = RGB(150, 96, 200);

COLORREF markColor(double relative, bool best) {
    if (best) return RGB(126, 196, 255);  // light blue
    const double t = std::clamp(1.0 + relative / kMarkWinRateWindow, 0.0, 1.0);
    return mixColor(kMarkRed, kMarkGreen, t);
}

// The colour of one row's verdict block: green at level, blue for a find -- the
// position turned out better than the search believed -- then a ramp that goes red
// at one "cost" and bends into purple at two.  Split in two ramps rather than one,
// because after red there is nothing left to say with a redder red; purple is the
// one colour the window does not otherwise use for a position.
COLORREF verdictColour(const MoveVerdict& verdict) {
    const bool quiet = std::fabs(verdict.winrate) < 0.01;
    const double find = quiet ? (verdict.hasScore ? verdict.score / kFindScore : 0.0)
                              : verdict.winrate / kFindWinRate;
    if (find >= 1.0) return kCyan;
    const double cost = verdictCost(verdict);
    if (cost <= 1.0) return mixColor(kMarkGreen, kMarkRed, cost);
    return mixColor(kMarkRed, kMarkPurple, cost - 1.0);
}

// Every visited result stays on the board; a proof remains visible even at zero
// visits.  This is also the set the ordinary hover can answer for.
std::vector<int> visibleMarks(const EngineAnalysisView& analysis,
                              const std::vector<int>& rankedCells) {
    return visibleAnalysisMarks(analysis, rankedCells);
}

void drawAnalysisMarks(HDC dc, const Layout& layout, const std::vector<int>& rankedCells) {
    const auto& analysis = currentAnalysis();
    const std::vector<int> visible = visibleMarks(analysis, rankedCells);
    if (visible.empty()) return;
    // The colours hang off the global first pick -- the top of the 选点 list: the
    // most visited estimate, or the best solved point -- not off the highest win
    // rate anywhere on the board.  A point may have a slightly higher rate than the
    // one the search actually picked; anchored at the pick it reads as level green.
    // The Ctrl-hover rows use the same anchor and the same markColor() ramp.
    const int firstPick = visible.front();
    const double firstRate = analysis.cells[firstPick].winrate;
    const int cell = layout.cell;
    const RECT& board = layout.board;

    const int radius = static_cast<int>(cell * 0.40);
    const int corner = std::max(2, radius / 4);
    const int rowHeight = std::max(8, (radius * 2) / 3);
    const int textTop = -radius;
    for (std::size_t rank = 0; rank < visible.size(); ++rank) {
        const int cellIndex = visible[rank];
        const auto& info = analysis.cells[cellIndex];
        const double rate = info.winrate;
        const double relative = rate - firstRate;
        const COLORREF colour = markColor(relative, cellIndex == firstPick);
        const int cx = board.left + xOf(cellIndex) * cell + cell / 2;
        const int cy = board.top + (8 - yOf(cellIndex)) * cell + cell / 2;
        const RECT mark{cx - radius, cy - radius, cx + radius, cy + radius};
        roundRect(dc, mark, corner, mixColor(kBoard, colour, 0.62), colour, std::max(1, scale(1)));
        // Which piece to play is half of the move: the same cell takes nine
        // numbers, and a mark that says "42%" says nothing about which of them.
        // The number sits on the top-right corner, raised, the way the count sits
        // on the chips: a superscript, not a fourth line.  Its colour is the side
        // that plays it -- the next move -- which is also what tells this badge
        // apart from the preview's step counter, the one bright yellow thing.
        const int dot = std::max(scale(6), radius / 3);
        const int dotX = cx + radius - dot / 2;
        const int dotY = cy - radius + dot / 2;
        filledCircle(dc, dotX, dotY, dot, g_position.sideToMove() == Player::Red ? kRed : kBlack,
                     RGB(248, 242, 228), std::max(1, scale(1)));
        drawTextAt(dc, std::to_wstring(info.move.number), dotX - dot, dotY - dot, dot * 2, dot * 2,
                   g_fontTiny, RGB(255, 245, 232));
        int y = cy + textTop;
        drawTextAt(dc, formatWinRate(rate), cx - radius, y, radius * 2, rowHeight, g_fontSmall,
                   RGB(28, 32, 38));
        y += rowHeight;
        // A fully proven cell has no estimate left for a visit count to explain.
        // A partially proven cell keeps it: its remaining numbers are estimates.
        if (info.visits > 0 && !analysisCellFullyProven(info)) {
            drawTextAt(dc, formatVisits(info.visits), cx - radius, y, radius * 2, rowHeight,
                       g_fontSmall, RGB(28, 32, 38));
        }
        y += rowHeight;
        std::wstring scoreText = L"--";
        if (info.hasScore) {
            scoreText = info.proven ? formatPoints(info.averageScore)
                                    : formatAverageScore(info.averageScore);
        }
        drawTextAt(dc, scoreText, cx - radius, y, radius * 2, rowHeight, g_fontSmall,
                   RGB(28, 32, 38));
        if (info.provenCount > 0 && info.provenCount < info.moveCount) {
            // Only that the proof is partial matters on the board; the exact
            // number of proven moves lives in the Ctrl-hover card.  A small gold
            // square says it without covering the score under the mark.
            const int side = std::max(scale(7), dot - scale(2));
            const int inset = scale(2);
            const RECT badge{cx + radius - side - inset, cy + radius - side - inset,
                             cx + radius - inset, cy + radius - inset};
            roundRect(dc, badge, std::max(1, scale(1)), kGold, RGB(255, 224, 138),
                      std::max(1, scale(1)));
        }
    }
}

// The Ctrl-hover detail card: one row per legal number of this cell the engine
// knows something about, and nothing for the numbers it has not looked at.
//
// The card is drawn entirely from the analysis the window already caches for the
// position: every snapshot carries each published cell's complete number list
// (cells[].numbers), so entering a cell shows what is held for it at once and
// the engine's streamed snapshots update that cache as they arrive.  There is no
// per-hover question and no placeholder to wait behind.  A cell the rules do not
// allow is a fact of the board, not missing engine data: it says so directly.
//
// Its width is taken from the measured text -- a win rate is at most "100%", a
// visit count at most "999k", a margin has one decimal -- so the columns have a
// known widest case and the card hugs its content instead of padding a wide
// table.  Rows are read the way the 选点 list is read: most visits first, then
// the higher win rate, then the bigger margin.  Each row carries that list's
// colour in a solid square left of the text: bright cyan for the first row, the
// list's dim blue for the rest.
void drawHoverMoveDetails(HDC dc, const RECT& client) {
    if ((GetKeyState(VK_CONTROL) & 0x8000) == 0 || g_hoverCell < 0 || searchDisplay()) return;

    // Whether a number may be placed here is the board's rule, not the engine's.
    int legalCount = 0;
    for (const Move& move : g_position.legalMoves()) {
        if (move.cell == g_hoverCell) ++legalCount;
    }
    const EngineAnalysisView& cached = currentAnalysis();
    const std::vector<CellAnalysisView>* numbers = nullptr;
    if (cached.valid && cached.hasCell[g_hoverCell] &&
        !cached.cells[g_hoverCell].numbers.empty()) {
        numbers = &cached.cells[g_hoverCell].numbers;
    }

    // The global first pick is a move in this analysis, not this cell's local
    // favourite.  It gets the bright blue; every other number is placed by the
    // same win-rate gap to its win rate that the board marks use.
    const std::vector<int> ranked =
        cached.valid ? rankAnalysisCells(cached, g_position) : std::vector<int>{};
    const Move firstPick = ranked.empty() ? Move{} : cached.cells[ranked[0]].move;
    const double firstRate = ranked.empty() ? 0.0 : cached.cells[ranked[0]].winrate;

    std::vector<const CellAnalysisView*> rows;
    if (numbers) {
        for (const CellAnalysisView& detail : *numbers) {
            if (detail.hasData) rows.push_back(&detail);
        }
        std::stable_sort(rows.begin(), rows.end(),
                         [](const CellAnalysisView* a, const CellAnalysisView* b) {
                             if (a->visits != b->visits) return a->visits > b->visits;
                             if (a->winrate != b->winrate) return a->winrate > b->winrate;
                             return a->averageScore > b->averageScore;
                         });
    }

    // One line above the rows: the cell, then what the proof covers.  Every legal
    // number counts, including those the engine has not looked at: one proven
    // number out of six is not a completely solved cell.  A proven win/loss
    // without its exact margin is not completely exact either -- that row still
    // prints "--", so the header must not call the cell completely solved.
    int proven = 0;
    int provenScored = 0;
    if (numbers) {
        for (const CellAnalysisView& detail : *numbers) {
            if (!detail.proven) continue;
            ++proven;
            if (detail.hasData && detail.hasScore) ++provenScored;
        }
    }
    std::wstring head = widen(squareName(g_hoverCell)) + L" ";
    if (legalCount == 0) head += L"无合法走法";
    else if (!numbers || rows.empty()) head += L"无分析";
    else if (proven == static_cast<int>(numbers->size())) {
        // "完全精确求解" promises every margin is an exact value.  A win/loss
        // proof can arrive before the exact solver finishes that cell's margins;
        // name that state rather than letting a few "--" rows contradict a
        // "completely solved" title.
        head += provenScored == proven ? L"完全精确求解"
                                       : L"胜负全部已证明 · 目差未全解";
    }
    else if (proven > 0) head += L"不完全精确求解";
    else head += L"没有精确求解";

    const auto scoreText = [](const CellAnalysisView& detail) {
        if (detail.hasData && detail.hasScore) {
            return detail.proven ? formatPoints(detail.averageScore)
                                 : formatAverageScore(detail.averageScore);
        }
        return std::wstring(L"--");
    };
    // A proven number is exact: its visit count only describes how the proof was
    // reached, not how much confidence is left.  Show the same "--" as an
    // unvisited number instead of the old search effort.
    const auto visitsText = [](const CellAnalysisView& detail) -> std::wstring {
        if (detail.proven || detail.visits <= 0) return L"--";
        return formatVisits(detail.visits);
    };

    const int padX = scale(10);
    const int padY = scale(5);
    const int lineHeight = scale(22);
    const int rowHeight = scale(22);
    const int swatch = scale(9);
    const int swatchGap = scale(6);
    const int gap = scale(10);
    const int flags = DT_VCENTER | DT_SINGLELINE;
    int numberW = 0, statusW = 0, rateW = 0, visitsW = 0, scoreW = 0;
    for (const CellAnalysisView* detail : rows) {
        const std::wstring number = std::to_wstring(detail->move.number);
        const std::wstring status = detail->proven ? L"已证明" : L"估算";
        numberW = std::max(numberW, textWidth(dc, number, g_fontUi));
        statusW = std::max(statusW, textWidth(dc, status, g_fontSmall));
        rateW = std::max(rateW, textWidth(dc, formatWinRate(detail->winrate), g_fontSmall));
        visitsW = std::max(visitsW, textWidth(dc, visitsText(*detail), g_fontSmall));
        scoreW = std::max(scoreW, textWidth(dc, scoreText(*detail), g_fontSmall));
    }
    if (!rows.empty()) {
        numberW += scale(2);
        statusW += scale(2);
        rateW += scale(2);
        visitsW += scale(2);
        scoreW += scale(2);
    }
    int contentW = textWidth(dc, head, g_fontUi);
    if (!rows.empty()) {
        contentW = std::max(contentW, swatch + swatchGap + numberW + gap + statusW + gap + rateW +
                                           gap + visitsW + gap + scoreW);
    }
    const int width = std::max(scale(96), contentW + padX * 2);
    const int height = padY + lineHeight +
                       (rows.empty() ? 0 : scale(2) + rowHeight * static_cast<int>(rows.size())) +
                       padY;
    POINT cursor{};
    GetCursorPos(&cursor);
    ScreenToClient(g_hwnd, &cursor);
    int left = cursor.x + scale(18);
    int top = cursor.y + scale(18);
    if (left + width > client.right - scale(8)) left = cursor.x - width - scale(18);
    if (top + height > client.bottom - scale(8)) top = cursor.y - height - scale(18);
    const int minLeft = static_cast<int>(client.left) + scale(8);
    const int minTop = static_cast<int>(client.top) + scale(8);
    const int maxLeft = std::max(minLeft, static_cast<int>(client.right) - width - scale(8));
    const int maxTop = std::max(minTop, static_cast<int>(client.bottom) - height - scale(8));
    left = std::clamp(left, minLeft, maxLeft);
    top = std::clamp(top, minTop, maxTop);

    const RECT panel{left, top, left + width, top + height};
    roundRect(dc, panel, scale(8), kPanelDeep, kGold, std::max(1, scale(1)));
    drawTextAt(dc, head, left + padX, top + padY, width - padX * 2, lineHeight, g_fontUi,
               (!numbers || rows.empty() || legalCount == 0) ? kMuted : kText, DT_LEFT | flags);

    int y = top + padY + lineHeight + scale(2);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const CellAnalysisView& detail = *rows[i];
        if (detail.proven) {
            const RECT row{left + scale(6), y, left + width - scale(6), y + rowHeight - scale(2)};
            roundRect(dc, row, scale(4), mixColor(kPanelDeep, kGold, 0.16));
        }
        int x = left + padX;
        const RECT square{x, y + (rowHeight - swatch) / 2, x + swatch,
                          y + (rowHeight - swatch) / 2 + swatch};
        const bool isFirstPick = !ranked.empty() && detail.move == firstPick;
        fillRectColor(dc, square, isFirstPick ? markColor(0.0, true)
                                               : markColor(detail.winrate - firstRate, false));
        x += swatch + swatchGap;
        drawTextAt(dc, std::to_wstring(detail.move.number), x, y, numberW, rowHeight, g_fontUi,
                   detail.proven ? kGold : kText, DT_CENTER | flags);
        x += numberW + gap;
        drawTextAt(dc, detail.proven ? L"已证明" : L"估算", x, y, statusW, rowHeight, g_fontSmall,
                   detail.proven ? kGold : kCyan, DT_LEFT | flags);
        x += statusW + gap;
        drawTextAt(dc, formatWinRate(detail.winrate), x, y, rateW, rowHeight, g_fontSmall, kText,
                   DT_RIGHT | flags);
        x += rateW + gap;
        drawTextAt(dc, visitsText(detail), x, y, visitsW, rowHeight, g_fontSmall, kMuted,
                   DT_RIGHT | flags);
        x += visitsW + gap;
        drawTextAt(dc, scoreText(detail), x, y, scoreW, rowHeight, g_fontSmall,
                   detail.proven ? kGold : kText, DT_RIGHT | flags);
        y += rowHeight;
    }
}

// Where the record goes next from the node on screen.  Analysis answers "what if";
// the move that was actually played is the one fact it cannot tell you, and after
// stepping back it is the move you are looking for.  It is an outline in the mover's
// own colour and shape, drawn outside the analysis mark so the numbers stay
// readable.  The other moves of the record at this position are outlines too, but
// thinner: they are how the game could have gone, not how it did.
void drawNextMoves(HDC dc, const Layout& layout) {
    // A game in progress has no "next" to show: the opponent's answer is not known,
    // and the rows that do exist belong to the position the game was started from.
    if (g_game.phase == GamePhase::Playing) return;
    const auto& children = g_record.childrenOf(g_record.current());
    if (children.empty()) return;
    const int cell = layout.cell;
    const RECT& board = layout.board;
    const Player mover = g_position.sideToMove();
    const COLORREF ink = mover == Player::Red ? kRed : kBlack;
    const auto& analysis = currentAnalysis();
    for (std::size_t i = 0; i < children.size(); ++i) {
        const RecordNode& child = g_record.node(children[i]);
        if (isPass(child.move)) continue;
        const bool trunk = i == 0;
        const int radius = static_cast<int>(cell * 0.475);
        const int cx = board.left + xOf(child.move.cell) * cell + cell / 2;
        const int cy = board.top + (8 - yOf(child.move.cell)) * cell + cell / 2;
        const COLORREF colour = trunk ? ink : mixColor(ink, kBoard, 0.45);
        outlineRound(dc, cx, cy, radius, trunk ? std::max(2, scale(2)) : 1, colour);
        // A mark on the same cell already carries the piece's number as its
        // superscript; without one, the outline has to say it.
        if (!analysis.hasCell[child.move.cell]) {
            drawTextAt(dc, std::to_wstring(child.move.number), cx - radius + scale(2),
                       cy - radius + scale(2), (radius - scale(2)) * 2, (radius - scale(2)) * 2,
                       g_fontPiece, colour);
        }
    }
}

// The traditional engine's only board mark: the best move.  A depth-first
// search does not report a value for every cell, so drawing a field of numbers
// would be drawing data that does not exist.  The mark is a stone-sized outline
// of the same rounded square drawStone() paints, with a blue interior so it is
// not mistaken for the record's next-move outline; the border is the colour of
// the side to move, so the colour says which piece would be played.
void drawSearchBest(HDC dc, const Layout& layout, const EngineAnalysisView& analysis) {
    if (!analysis.valid || !analysis.best.valid() || isPass(analysis.best)) return;
    if (!g_position.isLegal(analysis.best)) return;
    const int cell = layout.cell;
    const RECT& board = layout.board;
    const int cx = board.left + xOf(analysis.best.cell) * cell + cell / 2;
    const int cy = board.top + (8 - yOf(analysis.best.cell)) * cell + cell / 2;
    const int radius = static_cast<int>(cell * 0.37);
    const int corner = std::max(2, radius / 4);
    const COLORREF ink = g_position.sideToMove() == Player::Red ? kRed : kBlack;
    const RECT body{cx - radius, cy - radius, cx + radius, cy + radius};
    roundRect(dc, body, corner, mixColor(kBoard, kCyan, 0.60), ink,
              std::max(2, scale(2)));
    drawTextAt(dc, std::to_wstring(analysis.best.number), cx - radius, cy - radius, radius * 2,
               radius * 2, g_fontPiece, RGB(20, 30, 38));
}

// The mark under the cursor, when the pointer is on one: the same set the board
// draws, because a point it does not draw is a point that cannot be pointed at.
// Hovering one of these is what the line preview and the ownership of "what if I
// play this" both hang off.
const CellAnalysisView* hoveredMark() {
    if (!showsAnalysisNow()) return nullptr;
    if (g_hoverCell < 0) return nullptr;
    const auto& analysis = currentAnalysis();
    if (!analysis.valid || !analysis.hasCell[g_hoverCell]) return nullptr;
    const std::vector<int> visible =
        visibleMarks(analysis, rankAnalysisCells(analysis, g_position));
    if (std::find(visible.begin(), visible.end(), static_cast<int>(g_hoverCell)) == visible.end()) {
        return nullptr;
    }
    return &analysis.cells[g_hoverCell];
}

// The line the engine expects after the move under the cursor -- the main line, the
// one the panel would put first at every step.  It replaces the marks while it is
// shown: once the question is "and then what", the numbers are the clutter.  The
// traditional engine has exactly one mark, so hovering that marker previews the
// published `pv`; there is no per-cell line to look up.
const std::vector<Move>* hoveredLine() {
    if (searchDisplay() && showsAnalysisNow()) {
        const auto& analysis = currentAnalysis();
        if (analysis.valid && analysis.best.valid() && !isPass(analysis.best) &&
            g_hoverCell == analysis.best.cell && !analysis.pvLine.empty()) {
            return &analysis.pvLine;
        }
        return nullptr;
    }
    const CellAnalysisView* mark = hoveredMark();
    if (!mark) return nullptr;
    return mark->line.empty() ? nullptr : &mark->line;
}

// The forecast, drawn over the board rather than played into the position: the move
// under the cursor first, then its replies, each one fainter than the last.  Every
// stone says which move of the line it is, in the top-right corner, so "how far does
// this go" is answered by the line itself and nothing else has to be drawn.  The
// search-only line is the same: its first step is the move that was hovered.
void drawPreviewLine(HDC dc, const Layout& layout, const std::vector<Move>& line) {
    const int cell = layout.cell;
    const RECT& board = layout.board;
    Player side = g_position.sideToMove();
    for (std::size_t i = 0; i < line.size(); ++i) {
        const Move move = line[i];
        if (!isPass(move)) {
            const int cx = board.left + xOf(move.cell) * cell + cell / 2;
            const int cy = board.top + (8 - yOf(move.cell)) * cell + cell / 2;
            const int radius = static_cast<int>(cell * 0.355);
            const double fade = std::min(0.60, 0.16 + 0.11 * static_cast<double>(i));
            const COLORREF ink = side == Player::Red ? kRed : kBlack;
            const RECT body{cx - radius, cy - radius, cx + radius, cy + radius};
            roundRect(dc, body, std::max(2, radius / 4), mixColor(ink, kBoard, fade),
                      mixColor(kBoardLine, kBoard, 0.45), std::max(1, scale(1)));
            drawTextAt(dc, std::to_wstring(move.number), cx - radius, cy - radius, radius * 2,
                       radius * 2, g_fontPiece, mixColor(kBoard, kText, 0.30));
            const int dot = std::max(scale(7), radius / 3);
            const int dotX = cx + radius - dot / 2;
            const int dotY = cy - radius + dot / 2;
            // Step number: bright yellow with dark text, the one badge that is not
            // about a piece, so it cannot be read as one.
            filledCircle(dc, dotX, dotY, dot, kPreviewYellow, RGB(28, 32, 38),
                         std::max(1, scale(1)));
            drawTextAt(dc, std::to_wstring(i + 1), dotX - dot, dotY - dot, dot * 2, dot * 2,
                       g_fontTiny, RGB(28, 32, 38));
        }
        side = side == Player::Red ? Player::Black : Player::Red;
    }
}

// Who owns each cell, as a wash behind the board: red for the cells red scores,
// black for black, nothing where they are neutral.  Under `Predicted` the shade
// carries the network's confidence, so a cell it is unsure about stays pale
// instead of claiming a side; `Current` is what the position scores right now,
// which is certain, so it gets one shade.  With a mark under the pointer the
// prediction is the one after that move -- the board asking "and if I play this".
// A game against the engine keeps it off for the same reason the marks are: it is
// advice.
void drawOwnershipWash(HDC dc, const Layout& layout) {
    if (g_ownership == OwnershipMode::Off || !showsAnalysisNow()) return;
    // Predicted is a map the engine computes per cell; a traditional search has
    // none.  The menu disables it, and a setting carried over from an MCTS engine
    // must not make the board claim a prediction that does not exist.
    if (g_ownership == OwnershipMode::Predicted && searchDisplay()) return;
    const EngineAnalysisView* predicted = nullptr;
    const std::array<float, kCells>* hovered = nullptr;
    if (g_ownership == OwnershipMode::Predicted) {
        predicted = &currentAnalysis();
        if (!predicted->valid) return;
        if (hoveredMark() && g_hoverOwnershipMapsKey == g_position.key()) {
            const auto cached = g_hoverOwnershipMaps.find(g_hoverCell);
            if (cached != g_hoverOwnershipMaps.end()) hovered = &cached->second;
        }
        if (!hovered && !predicted->hasOwnership) return;
    }
    // Predicted values are from the side to move's point of view, and the hovered
    // map is the child's brought into that frame by the engine; the current map is
    // the board's own, so a positive value is red whatever the turn is.
    const bool moverIsRed = !predicted || g_position.sideToMove() == Player::Red;
    const COLORREF plusInk = moverIsRed ? kRed : kBlack;
    const COLORREF minusInk = moverIsRed ? kBlack : kRed;
    const int cell = layout.cell;
    const RECT& board = layout.board;
    for (int index = 0; index < kCells; ++index) {
        const double value =
            predicted ? (hovered ? (*hovered)[static_cast<std::size_t>(index)]
                                 : predicted->ownership[static_cast<std::size_t>(index)])
                      : static_cast<double>(g_position.scoreCell(index));
        const double strength = std::min(1.0, std::fabs(value));
        // A cell the position calls neutral scores 0 and has nothing to say; a
        // predicted value under about a twentieth is the model saying "undecided",
        // and a wash there would read as a claim it did not make.
        if (strength < 0.05) continue;
        const COLORREF ink = value > 0.0 ? plusInk : minusInk;
        // GDI has no alpha on a bitmap: "half transparent" is a mix towards the
        // board, which is what the marks and the preview already do.
        const COLORREF tint = mixColor(kBoard, ink, predicted ? 0.15 + 0.50 * strength : 0.35);
        const int x = xOf(index);
        const int y = yOf(index);
        const RECT box{board.left + x * cell, board.top + (8 - y) * cell,
                       board.left + (x + 1) * cell, board.top + (9 - y) * cell};
        fillRectColor(dc, box, tint);
    }
}

void drawBoard(HDC dc, const Layout& layout, const std::vector<int>& rankedCells) {
    const int cell = layout.cell;
    const RECT& board = layout.board;
    const std::vector<Move>* preview = hoveredLine();

    fillRectColor(dc, board, kBoard);
    for (int i = 0; i < scale(5); ++i) {
        RECT edge{board.left + i, board.top + i, board.right - i, board.bottom - i};
        HBRUSH brush = CreateSolidBrush(i == 0 ? kBoardLine : kBoard);
        FrameRect(dc, &edge, brush);
        DeleteObject(brush);
    }
    // Under the grid, so the lines stay crisp over it.
    drawOwnershipWash(dc, layout);
    for (int i = 0; i <= 9; ++i) {
        const int x = board.left + i * cell;
        const int y = board.top + i * cell;
        line(dc, x, board.top, x, board.bottom, kBoardLine, i == 0 || i == 9 ? 2 : 1);
        line(dc, board.left, y, board.right, y, kBoardLine, i == 0 || i == 9 ? 2 : 1);
    }

    if (g_ownership != OwnershipMode::Off && showsAnalysisNow()) {
        Bitboard balanced;
        const auto owned = g_position.absoluteOwnership(&balanced);
        const int inset = std::max(1, cell / 20);
        const int length = std::max(2, cell / 7);
        for (int square = 0; square < kCells; ++square) {
            const bool red = owned[0].test(square);
            const bool neutral = balanced.test(square);
            if (!red && !owned[1].test(square) && !neutral) continue;
            const int x = board.left + xOf(square) * cell;
            const int y = board.top + (8 - yOf(square)) * cell;
            if (neutral) {
                const int center = x + cell / 2;
                const int top = y + inset + scale(2);
                line(dc, center - length / 2, top, center + length / 2, top, kMuted, scale(1));
                line(dc, center - length / 2, top + scale(3), center + length / 2, top + scale(3),
                     kMuted, scale(1));
                continue;
            }
            const COLORREF ink = red ? kRed : kBlack;
            line(dc, x + inset, y + inset + length, x + inset + length, y + inset, ink, scale(2));
            line(dc, x + cell - inset - length, y + cell - inset,
                 x + cell - inset, y + cell - inset - length, ink, scale(2));
        }
    }

    if (!preview) drawAnalysisMarks(dc, layout, rankedCells);

    for (int i = 0; i < 9; ++i) {
        const std::wstring letter(1, static_cast<wchar_t>(L'a' + i));
        const std::wstring number = std::to_wstring(9 - i);
        const int cx = board.left + i * cell + cell / 2;
        drawTextAt(dc, letter, cx - cell / 2, board.top - scale(24), cell, scale(20), g_fontCoord,
                   kMuted);
        drawTextAt(dc, letter, cx - cell / 2, board.bottom + scale(4), cell, scale(20), g_fontCoord,
                   kMuted);
        const int cy = board.top + i * cell + cell / 2;
        drawTextAt(dc, number, board.left - scale(24), cy - cell / 2, scale(20), cell, g_fontCoord,
                   kMuted);
        drawTextAt(dc, number, board.right + scale(4), cy - cell / 2, scale(20), cell, g_fontCoord,
                   kMuted);
    }

    if (!preview && g_hoverCell >= 0 && humanToMove() && !g_thinking &&
        g_position.stoneAt(g_hoverCell) == 0 &&
        g_position.remaining(g_position.sideToMove(), g_selected) > 0) {
        const int x = xOf(g_hoverCell);
        const int y = yOf(g_hoverCell);
        const int cx = board.left + x * cell + cell / 2;
        const int cy = board.top + (8 - y) * cell + cell / 2;
        drawStone(dc, cx, cy, static_cast<int>(cell * 0.36), g_position.sideToMove() == Player::Red,
                  g_selected, true);
    }

    // The move that reached this node.  It used to be a gold ring, which sat on a
    // tan board at almost the same colour and disappeared; now it is a dark ring
    // with a light one outside it, so it reads on the board, on a red stone and on
    // a black one.
    const Move last = g_record.current() > 0 ? g_position.lastMove() : Move{};
    for (int y = 0; y < 9; ++y) {
        for (int x = 0; x < 9; ++x) {
            const int cellIndex = index(x, y);
            const int stone = g_position.stoneAt(cellIndex);
            if (stone == 0) continue;
            const int cx = board.left + x * cell + cell / 2;
            const int cy = board.top + (8 - y) * cell + cell / 2;
            const int radius = static_cast<int>(cell * 0.37);
            drawStone(dc, cx, cy, radius, stone > 0, stone > 0 ? stone : -stone);
            if (!isPass(last) && last.valid() && last.cell == cellIndex) {
                const int grow = scale(5);
                outlineRound(dc, cx, cy, radius + grow, std::max(2, scale(3)), RGB(38, 32, 24));
                outlineRound(dc, cx, cy, radius + grow + std::max(2, scale(3)), scale(1),
                             RGB(252, 247, 236));
            }
        }
    }

    if (preview) {
        drawPreviewLine(dc, layout, *preview);
    } else {
        drawNextMoves(dc, layout);
        if (searchDisplay() && showsAnalysisNow()) {
            drawSearchBest(dc, layout, currentAnalysis());
        }
    }
}

// ---------------------------------------------------------------------------
// Left panel: everything the analysis produced
// ---------------------------------------------------------------------------
// The chart is always Red's view: the engine reports from the side to move, and a
// curve that flips perspective every ply is unreadable.
double redWinRate(const EngineAnalysisView& view, int depth) {
    return (depth % 2 == 0) ? view.winrate : 1.0 - view.winrate;
}

double redScore(const EngineAnalysisView& view, int depth) {
    return (depth % 2 == 0) ? view.averageScore : -view.averageScore;
}

// The score axis gets numbers, the win-rate axis does not: the win rate is always
// 0-100% and its curve is read against the band, while the score is what grows with
// the position -- on move 40 the same curve can mean +3 or +30.
double scoreStep(double maxScore) {
    static const double steps[] = {1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0};
    for (double step : steps) {
        // Two or three labels a side: one is not a scale, four is a grid.
        if (maxScore / step <= 3.0 + 1e-9) return step;
    }
    return 100.0;
}

// The trunk of the record, one entry per column of the chart: the start position,
// then one column per move through the node on screen and on to the end of the
// game.  The empty board is a position like any other -- it has an evaluation, so
// it gets the first column.
std::vector<int> chartTrunk() {
    std::vector<int> line = g_record.mainLine(g_record.current());
    line.insert(line.begin(), 0);  // the root: id 0 is always the start position
    return line;
}

// The plot inside the chart's box: a small margin at the top and bottom, and a
// gutter on the right for the score labels so they never sit on the curves.
RECT chartPlot(const RECT& box) {
    return {box.left + scale(8), box.top + scale(12), box.right - scale(26),
            box.bottom - scale(12)};
}

// The move under a click on the chart.  The columns are the moves, so the answer is
// the nearest one: pointing at a point on the curve is how you ask for that move.
bool chartNodeAt(POINT point, int* node) {
    if (!contains(g_chartOnScreen, point)) return false;
    const std::vector<int> trunk = chartTrunk();
    if (trunk.empty()) return false;
    const RECT plot = chartPlot(g_chartOnScreen);
    if (plot.right - plot.left < scale(40)) return false;
    const int columns = std::max(2, static_cast<int>(trunk.size()));
    const double stepX = static_cast<double>(plot.right - plot.left) / (columns - 1);
    const int column = std::clamp(
        static_cast<int>(std::lround(static_cast<double>(point.x - plot.left) / stepX)), 0,
        static_cast<int>(trunk.size()) - 1);
    *node = trunk[static_cast<std::size_t>(column)];
    return true;
}

// The whole game, not just the line to the node on screen.  A record is a tree, and
// a chart of a tree needs one line: the trunk is drawn solid -- children[0]
// everywhere, the rows the record panel shows without an indent -- from the start,
// through the node on screen, and on to the end of the game.  Only at the node on
// screen is the first alternative drawn dashed as well, because that is the fork
// the user is looking at; a fork further along is not, it just follows the trunk.
// `scoreOnly` is for the traditional engine: it has a score but no win rate, so
// the chart keeps the score curve and drops the win-rate band instead of drawing
// a flat 50% line that would be invented data.
void drawChart(HDC dc, const RECT& box, bool scoreOnly = false) {
    if (box.bottom - box.top < scale(60)) return;
    const int node = g_record.current();
    const int width = box.right - box.left;
    roundRect(dc, box, scale(8), kPanelDeep);
    g_chartOnScreen = box;

    // The trunk already runs from the start through this node and on to the end of
    // the game; anything appended after it would draw the tail of the game a second
    // time, one column further right.
    std::vector<int> main = chartTrunk();
    std::vector<int> alternative;
    // The fork sits at the column of the position it forks from -- which now
    // includes the empty board, so an opening with two first moves is drawn dashed
    // from the start column like any other fork.
    if (g_record.childrenOf(node).size() >= 2) {
        // The fork itself first, so the dashed line leaves the solid one at the
        // point where they actually part.
        alternative.push_back(node);
        for (int walk = g_record.childrenOf(node)[1];;) {
            alternative.push_back(walk);
            if (g_record.childrenOf(walk).empty()) break;
            walk = g_record.childrenOf(walk).front();
        }
    }
    const int forkColumn = g_record.depth(node);

    int analysed = 0;
    for (int id : main) {
        if (g_record.node(id).analysis.valid) ++analysed;
    }
    if (analysed == 0) {
        const wchar_t* message = L"走势：这条线还没有分析";
        drawTextAt(dc, message, box.left + scale(8), box.top, width - scale(16),
                   box.bottom - box.top, g_fontSmall, kMuted);
        return;
    }

    const RECT plot = chartPlot(box);
    const int plotTop = plot.top;
    const int plotBottom = plot.bottom;
    const int plotLeft = plot.left;
    const int plotRight = plot.right;
    if (plotBottom - plotTop < scale(20) || plotRight - plotLeft < scale(40)) return;
    const int columns = std::max(2, static_cast<int>(main.size()));
    const double stepX = static_cast<double>(plotRight - plotLeft) / (columns - 1);
    const auto xAt = [&](int column) {
        return plotLeft + static_cast<int>(std::lround(column * stepX));
    };
    const auto yWin = [&](double rate) {
        return plotBottom - static_cast<int>(std::lround((plotBottom - plotTop) * std::clamp(rate, 0.0, 1.0)));
    };

    // Score curve: its own scale, symmetric around 0.
    double maxScore = 2.0;
    for (const std::vector<int>* curve : {&main, &alternative}) {
        for (int id : *curve) {
            const auto& view = g_record.node(id).analysis;
            if (!view.valid || !view.hasScore) continue;
            maxScore = std::max(maxScore, std::fabs(redScore(view, g_record.depth(id))));
        }
    }
    const auto yScore = [&](double score) {
        const double t = std::clamp(score / maxScore, -1.0, 1.0);
        return plotBottom - static_cast<int>(std::lround((plotBottom - plotTop) * (t + 1.0) / 2.0));
    };

    // The win-rate band.  There is no alpha on a GDI bitmap, so "half transparent"
    // is a colour mixed towards the panel: two faint lines at 100% and 0% so a curve
    // near the edge reads as "one side is winning", not as a clipped line.  A
    // score-only chart has no win-rate axis at all; its zero line is drawn below.
    if (!scoreOnly) {
        const COLORREF band = mixColor(kPanelDeep, kCyan, 0.40);
        line(dc, plotLeft, plotTop, plotRight, plotTop, band);
        line(dc, plotLeft, plotBottom, plotRight, plotBottom, band);
        line(dc, plotLeft, yWin(0.5), plotRight, yWin(0.5), RGB(58, 66, 80));
    } else {
        line(dc, plotLeft, yScore(0.0), plotRight, yScore(0.0), RGB(58, 66, 80));
    }

    // Score labels, +step, -step, ... up to the range.  Every one also gets a faint
    // rule, so a point's margin can be read off the chart instead of guessed.
    // Without a single score in the game there is nothing to label and the axis is
    // not drawn: an empty scale would suggest the margins were all zero.
    bool haveScore = false;
    for (const std::vector<int>* curve : {&main, &alternative}) {
        for (int id : *curve) {
            const auto& view = g_record.node(id).analysis;
            if (view.valid && view.hasScore) haveScore = true;
        }
    }
    if (haveScore) {
        const double step = scoreStep(maxScore);
        for (double value = step; value <= maxScore + 1e-9; value += step) {
            for (double signedValue : {value, -value}) {
                const int y = yScore(signedValue);
                line(dc, plotLeft, y, plotRight, y, RGB(44, 50, 60));
                drawTextAt(dc, formatPoints(signedValue), plotRight + scale(2), y - scale(7),
                           scale(22), scale(14), g_fontSmall, RGB(150, 126, 70),
                           DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
            }
        }
    }

    // Where the node on screen sits in the whole game.  It is a locator, not a
    // curve, so it has to be readable at a glance: a dark grey line on a dark panel
    // was invisible at the size this chart is drawn.  The start is a column too, so
    // it gets the line at the left edge.
    const COLORREF here = mixColor(kPanelDeep, kText, 0.55);
    line(dc, xAt(forkColumn), plotTop, xAt(forkColumn), plotBottom, here, 2);

    // A segment is drawn only between two *analysed* points: a gap is the honest
    // rendering of "the engine never looked at this position".
    const auto drawLine = [&](const std::vector<int>& nodes, int firstColumn, bool dashed) {
        const COLORREF winColour = dashed ? mixColor(kPanelDeep, kCyan, 0.70) : kCyan;
        const COLORREF scoreColour = dashed ? mixColor(kPanelDeep, kGold, 0.70) : kGold;
        int previous = -1;
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            const auto& view = g_record.node(nodes[i]).analysis;
            if (!view.valid) {
                previous = -1;
                continue;
            }
            if (previous >= 0) {
                const auto& before = g_record.node(nodes[static_cast<std::size_t>(previous)]).analysis;
                const int depthBefore = g_record.depth(nodes[static_cast<std::size_t>(previous)]);
                const int depthNow = g_record.depth(nodes[i]);
                // GDI only draws a dashed style on a one-pixel pen: a thicker one
                // is solid whatever the style says.
                const int penWidth = dashed ? 1 : 2;
                if (!scoreOnly) {
                    line(dc, xAt(firstColumn + previous), yWin(redWinRate(before, depthBefore)),
                         xAt(firstColumn + static_cast<int>(i)), yWin(redWinRate(view, depthNow)),
                         winColour, penWidth, dashed);
                }
                if (before.hasScore && view.hasScore) {
                    line(dc, xAt(firstColumn + previous), yScore(redScore(before, depthBefore)),
                         xAt(firstColumn + static_cast<int>(i)), yScore(redScore(view, depthNow)),
                         scoreColour, penWidth, dashed);
                }
            }
            previous = static_cast<int>(i);
        }
    };
    drawLine(main, 0, false);
    if (alternative.size() >= 2) drawLine(alternative, forkColumn, true);

    const auto drawDots = [&](const std::vector<int>& nodes, int firstColumn, bool dim) {
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            const auto& view = g_record.node(nodes[i]).analysis;
            if (!view.valid) continue;
            const bool here = nodes[i] == node;
            const int dot = here ? scale(4) : (dim ? scale(2) : scale(3));
            const int cx = xAt(firstColumn + static_cast<int>(i));
            const int depth = g_record.depth(nodes[i]);
            if (!scoreOnly) {
                filledCircle(dc, cx, yWin(redWinRate(view, depth)), dot,
                             dim ? mixColor(kPanelDeep, kCyan, 0.6) : kCyan);
            }
            if (view.hasScore) {
                filledCircle(dc, cx, yScore(redScore(view, depth)), dot,
                             dim ? mixColor(kPanelDeep, kGold, 0.6) : kGold);
            }
        }
    };
    drawDots(main, 0, false);
    drawDots(alternative, forkColumn, true);
}

// A game can end three ways: the stones ran out (the rules decide the result), a
// resignation (one side wins by giving up), or 结束对局 (the position is judged as
// it stands).  Only the first is a terminal position, so "the game is over" is not
// the same question as "position.gameOver()" -- the session carries the other two.
bool reviewOver() {
    return g_position.gameOver() ||
           (g_game.phase == GamePhase::Finished && g_record.current() == g_game.finalNode);
}

Outcome reviewOutcome() {
    if (g_position.gameOver()) return g_position.outcome(g_aValue);
    return g_game.phase == GamePhase::Finished ? g_game.result : Outcome::Ongoing;
}

// The traditional engine's whole answer, written as the engine reports it.  A
// win rate, a margin or five candidate rows are MCTS outputs; this search has none
// of them.  Its trend chart plots the score it does publish, never a win rate.
std::wstring searchPvText(const EngineAnalysisView& view) {
    if (view.pv.empty()) return L"--";
    std::wstring text;
    std::string::size_type start = 0;
    while (start <= view.pv.size()) {
        const std::string::size_type comma = view.pv.find(',', start);
        const std::string step =
            view.pv.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!step.empty()) {
            if (!text.empty()) text += L" ";
            std::wstring shown = widen(step);
            // The board and the record spell a move "b2-9"; the protocol spells
            // the same move "b2:9".  One line of the panel should not switch
            // alphabets halfway through.
            std::replace(shown.begin(), shown.end(), L':', L'-');
            text += shown;
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return text.empty() ? std::wstring(L"--") : text;
}

std::wstring searchTimeText(const EngineAnalysisView& view) {
    if (view.elapsedMs <= 0) return L"--";
    if (view.elapsedMs < 1000) return std::to_wstring(view.elapsedMs) + L" ms";
    std::wostringstream out;
    out << std::fixed << std::setprecision(2) << (static_cast<double>(view.elapsedMs) / 1000.0)
        << L" s";
    return out.str();
}

void drawSearchPanel(HDC dc, const Layout& layout) {
    const RECT& box = layout.left;
    roundRect(dc, box, scale(12), kPanel);
    const int x = box.left + scale(14);
    const int width = (box.right - box.left) - scale(28);
    int y = box.top + scale(12);
    const auto& analysis = currentAnalysis();
    const bool over = reviewOver();
    const Player side = g_position.sideToMove();

    if (over) {
        drawTextAt(dc, L"终局", x, y, width, scale(26), g_fontTurn, kMuted,
                   DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        y += scale(30);
        const Outcome outcome = reviewOutcome();
        std::wstring verdict = outcomeText(outcome);
        if (!g_game.note.empty()) verdict += L" · " + g_game.note;
        drawTextAt(dc, verdict, x, y, width, scale(24), g_fontUi, kText,
                   DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        y += scale(30);
        drawTextAt(dc, L"分值", x, y, scale(48), scale(24), g_fontSmall, kMuted,
                   DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        drawTextAt(dc, signedDecimal(g_position.finalScore(g_aValue)), x + scale(48), y,
                   width - scale(48), scale(24), g_fontBig, kText,
                   DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
        return;
    }

    // Who is to move.  It is the one line that is about the position, not the
    // search; everything below is the engine's answer.
    const COLORREF sideColour = side == Player::Red ? kRed : RGB(15, 17, 22);
    filledCircle(dc, x + scale(7), y + scale(12), scale(6), sideColour,
                 side == Player::Red ? RGB(244, 164, 150) : kBlackSoft, 1);
    drawTextAt(dc, side == Player::Red ? L"红方行棋" : L"黑方行棋", x + scale(20), y,
               width - scale(20), scale(24), g_fontTurn, kText,
               DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    y += scale(32);

    const bool have = analysis.valid;
    // The same red/black split the MCTS panel has, but its position comes from the
    // score, not a win rate.  [-5, 5] is the useful range of a position value:
    // +5 fills the bar red, -5 fills it black, 0 is the midpoint.  A traditional
    // search publishes no win rate, so this is the only honest way to place it.
    double redPart = 0.5;
    if (have && analysis.hasScore) {
        const double redScore = side == Player::Red ? analysis.averageScore
                                                    : -analysis.averageScore;
        redPart = std::clamp((redScore + 5.0) / 10.0, 0.0, 1.0);
    }
    RECT split{x, y, x + width, y + scale(10)};
    roundRect(dc, split, scale(5), RGB(20, 22, 27));
    RECT redSplit = split;
    redSplit.right = split.left + static_cast<int>(
                                      std::lround((split.right - split.left) * redPart));
    if (redSplit.right > redSplit.left) roundRect(dc, redSplit, scale(5), kRed);
    y += scale(10) + scale(14);

    drawTextAt(dc, L"最优着法", x, y, width, scale(18), g_fontSmall, kMuted,
               DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    y += scale(22);
    drawTextAt(dc, have && analysis.best.valid() ? moveLabel(analysis.best) : std::wstring(L"--"),
               x, y, width, scale(34), g_fontBig, have ? kText : kMuted,
               DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    y += scale(38);

    drawTextAt(dc, L"主变", x, y, width, scale(18), g_fontSmall, kMuted,
               DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    y += scale(20);
    drawTextRect(dc, have ? searchPvText(analysis) : std::wstring(L"--"),
                 RECT{x, y, x + width, y + scale(58)}, g_fontSmall, have ? kText : kMuted,
                 DT_LEFT | DT_TOP | DT_WORDBREAK | DT_END_ELLIPSIS);
    y += scale(62);

    drawTextAt(dc, L"搜索", x, y, width, scale(18), g_fontSmall, kMuted,
               DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    // The numbers alone cannot say whether they are still growing: an unlimited
    // search that has been stopped and one that is running look identical until
    // the next snapshot arrives.  One word, on the heading's own line.
    std::wstring searchState;
    if (g_analysisOn || g_analysisStopping) searchState = L"搜索中";
    else if (g_analysisFinished) searchState = L"已达上限";
    else if (have) searchState = L"已暂停";
    if (!searchState.empty()) {
        drawTextAt(dc, searchState, x, y, width, scale(18), g_fontSmall, kMuted,
                   DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
    }
    y += scale(20);
    std::wstring effort = L"--";
    if (have) {
        const long long nodes = std::max<long long>(analysis.nodes, analysis.visits);
        effort = std::to_wstring(nodes) + L" 节点";
        if (analysis.depth > 0) effort += L" · " + std::to_wstring(analysis.depth) + L" 层";
        effort += L" · " + searchTimeText(analysis);
    }
    drawTextAt(dc, effort, x, y, width, scale(20), g_fontUi, have ? kText : kMuted,
               DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
    y += scale(28);

    drawTextAt(dc, L"分值", x, y, width, scale(18), g_fontSmall, kMuted,
               DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    y += scale(22);
    const std::wstring score = have && analysis.hasScore ? signedDecimal(analysis.averageScore)
                                                         : std::wstring(L"--");
    drawTextAt(dc, score, x, y, width, scale(30), g_fontBig, have && analysis.hasScore ? kText : kMuted,
               DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    y += scale(34);

    if (have && !analysis.mode.empty()) {
        std::wstring shown = widen(analysis.mode);
        for (wchar_t& ch : shown) {
            if (ch >= L'a' && ch <= L'z') ch = static_cast<wchar_t>(ch - L'a' + L'A');
        }
        if (shown == L"V4E") shown = L"V4-E";
        drawTextAt(dc, L"模式 " + shown, x, y, width, scale(18), g_fontSmall,
                   kMuted, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    }
    y += scale(26);

    // Search-only chart: a score curve, no win-rate curve.  It is the same record
    // trunk the MCTS chart follows, so stepping through the game keeps the same
    // "where am I" line and a click still jumps to that move.
    const int chartBottom = box.bottom - scale(12);
    if (chartBottom - y >= scale(80)) {
        drawChart(dc, RECT{x, y, x + width, chartBottom}, true);
    }
}

void drawLeftPanel(HDC dc, const Layout& layout, const std::vector<int>& rankedCells) {
    if (searchDisplay()) {
        drawSearchPanel(dc, layout);
        return;
    }
    const RECT& box = layout.left;
    roundRect(dc, box, scale(12), kPanel);
    const int x = box.left + scale(14);
    const int width = (box.right - box.left) - scale(28);
    int y = box.top + scale(10);
    const auto& analysis = currentAnalysis();

    // 行棋方, or the end of the game.  A finished game is not a headline: the
    // header says so in grey and the row below carries the result.
    const bool over = reviewOver();
    const Player side = g_position.sideToMove();
    if (over) {
        filledCircle(dc, x + scale(8), y + scale(11), scale(6), RGB(92, 98, 110));
        drawTextAt(dc, L"终局", x + scale(22), y, width - scale(22), scale(24), g_fontTurn, kMuted,
                   DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    } else {
        const COLORREF sideColour = side == Player::Red ? kRed : RGB(15, 17, 22);
        filledCircle(dc, x + scale(8), y + scale(11), scale(6), sideColour,
                     side == Player::Red ? RGB(244, 164, 150) : kBlackSoft, 1);
        // Who is thinking: against a human it is "the computer", between two
        // machines it is one of them, and the board alone does not say which.
        std::wstring turn;
        if (g_thinking) {
            if (g_game.kind == GameKind::AiVsAi) {
                turn = side == Player::Red ? L"红方思考中…" : L"黑方思考中…";
            } else {
                turn = L"电脑思考中…";
            }
        } else {
            turn = side == Player::Red ? L"红方行棋" : L"黑方行棋";
        }
        drawTextAt(dc, turn, x + scale(22), y, width - scale(22), scale(24), g_fontTurn, kText,
                   DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
    }
    y += scale(26);

    // The bar splits the board between the two sides; over a finished game it is
    // the result, and repeating that as a win rate would only say it twice.
    double redRate = 0.5;
    if (over) {
        const Outcome outcome = reviewOutcome();
        const COLORREF colour = outcome == Outcome::RedWin ? kRedSoft
                                : outcome == Outcome::BlackWin ? RGB(198, 204, 216)
                                                               : kGreen;
        // "红胜 · 认输": the verdict and how it came about.  A game that ended in
        // the middle of the board has no other place to say the score, so the row
        // carries the position's own number.
        std::wstring verdict = outcomeText(outcome);
        if (!g_game.note.empty()) verdict += L" · " + g_game.note;
        drawTextAt(dc, verdict, x, y, width / 2, scale(20), g_fontUi, colour,
                   DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        drawTextAt(dc, signedDecimal(g_position.finalScore(g_aValue)), x + width / 2, y,
                   width / 2, scale(20), g_fontSmall, kMuted,
                   DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
    } else {
        double rate = 0.5;
        bool hasRate = false;
        std::wstring scoreText = L"--";
        if (analysis.valid) {
            // The engine's own choice, in its own terms: the search's value for that
            // move, or the exact value when it is solved.  "The engine's choice" is
            // the top row, so the header reads the number the list starts with -- a
            // stored analysis may still carry a `best` from the days when a solved
            // loss outranked everything.
            const int bestCell = !rankedCells.empty() ? rankedCells.front() : analysis.best.cell;
            if (bestCell >= 0 && bestCell < kCells && analysis.hasCell[bestCell]) {
                rate = analysis.cells[bestCell].winrate;
            } else {
                rate = analysis.winrate;
            }
            hasRate = true;
            if (analysis.hasScore) scoreText = signedDecimal(analysis.averageScore);
        }
        redRate = side == Player::Red ? rate : 1.0 - rate;
        drawTextAt(dc, hasRate ? L"胜率 " + formatWinRate(redRate) : L"胜率 --", x, y,
                   width / 2, scale(20), g_fontUi, hasRate ? kText : kMuted,
                   DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        drawTextAt(dc, L"目差 " + scoreText, x + width / 2, y, width / 2, scale(20), g_fontUi,
                   analysis.hasScore ? kText : kMuted, DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
    }
    y += scale(22);

    RECT bar{x, y, x + width, y + scale(14)};
    if (over) {
        // A finished game has a winner, not a split: an all-black bar on a black
        // win would look like "no data", so the whole bar takes the winner's colour.
        const Outcome outcome = reviewOutcome();
        const COLORREF won = outcome == Outcome::RedWin ? kRed
                             : outcome == Outcome::BlackWin ? RGB(74, 79, 90) : kGreen;
        roundRect(dc, bar, scale(7), won);
    } else {
        roundRect(dc, bar, scale(7), RGB(20, 22, 27));  // black side
        RECT redPart = bar;
        redPart.right = bar.left + static_cast<int>(std::lround((bar.right - bar.left) * std::clamp(redRate, 0.0, 1.0)));
        if (redPart.right > redPart.left) roundRect(dc, redPart, scale(7), kRed);
    }
    y += scale(14) + scale(10);
    if (!over && !analysis.proven) {
        const bool available = analysis.valid && analysis.hasValueUncertainty;
        wchar_t uncertainty[48] = L"不确定度：--";
        if (available)
            std::swprintf(uncertainty, 48, L"不确定度：%.2f%%", analysis.valueUncertainty * 100.0);
        drawTextAt(dc, uncertainty, x, y, width, scale(18), g_fontSmall,
                   kMuted, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        y += scale(22);
    }

    // Nothing to analyse and no move to pick once the board is full: the rest of
    // the panel is the result and the chart.  A game that ended early (resignation,
    // 结束对局) still has moves to look at, so those sections stay.
    if (!g_position.gameOver()) {
        // AI 评估: how much the search has spent, and how fast.
        drawTextAt(dc, L"AI评估", x, y, scale(56), scale(18), g_fontSmall, kMuted,
                   DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        std::wstring engineLine = L"--";
        if (analysis.valid) {
            engineLine = analysisEffortText(analysis, liveRate());
        } else if (g_engineChoice != EngineChoice::Off) {
            engineLine = g_analysisOn ? L"搜索中…" : L"空格开始分析";
        }
        drawTextAt(dc, engineLine, x + scale(56), y, width - scale(56), scale(18), g_fontSmall,
                   g_engineChoice == EngineChoice::Off ? kMuted : kCyan,
                   DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        y += scale(20);
        // The status line is drawn whether or not an engine is running: "没有模型：把
        // .bin 放进 models/" is exactly the sentence a weightless package has to say,
        // and it used to be swallowed because the engine was off.
        if (!g_engineMessage.empty()) {
            drawTextAt(dc, g_engineMessage, x + scale(56), y, width - scale(56), scale(16), g_fontSmall,
                       kMuted, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            y += scale(18);
        }
        y += scale(4);
        line(dc, x, y, x + width, y, RGB(58, 66, 80));
        y += scale(8);

        // 选点: one row per distinct move.  Solved points are marked and take their
        // place in the same order as the estimates (rankAnalysisCells).
        drawTextAt(dc, L"选点", x, y, scale(56), scale(18), g_fontSmall, kMuted,
                   DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        y += scale(20);
        if (analysis.valid && !rankedCells.empty()) {
            std::vector<int> rows = distinctSymmetricCells(rankedCells, analysis, g_position);
            int count = std::min<int>(5, static_cast<int>(rows.size()));
            for (int i = 0; i < count; ++i) {
                const auto& info = analysis.cells[rows[i]];
                const double value = info.winrate;
                const int rowY = y + i * scale(23);
                const std::wstring label = moveLabel(info.move);
                drawTextAt(dc, label, x, rowY, scale(46), scale(20), g_fontUi,
                           i == 0 ? kText : kMuted, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
                if (info.proven && info.hasScore) {
                    drawTextAt(dc, L"解", x + scale(42), rowY, scale(16), scale(20), g_fontSmall, kGold,
                               DT_LEFT | DT_VCENTER | DT_SINGLELINE);
                }
                RECT track{x + scale(60), rowY + scale(7), x + width - scale(88), rowY + scale(15)};
                roundRect(dc, track, scale(3), RGB(55, 62, 75));
                RECT fill = track;
                fill.right = fill.left + static_cast<int>(std::lround((track.right - track.left) *
                                                                    std::clamp(value, 0.0, 1.0)));
                if (fill.right > fill.left) {
                    roundRect(dc, fill, scale(3), i == 0 ? kCyan : RGB(76, 140, 176));
                }
                drawTextAt(dc, formatWinRate(value), x + width - scale(86), rowY, scale(40), scale(20),
                           g_fontSmall, i == 0 ? kText : kMuted,
                           DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
                std::wstring score = L"--";
                if (info.hasScore) score = signedDecimal(info.averageScore);
                if (info.proven && info.hasScore) score = formatPoints(info.averageScore);
                drawTextAt(dc, score, x + width - scale(44), rowY, scale(44), scale(20), g_fontSmall,
                           info.proven ? kGold : kMuted, DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
            }
            y += count * scale(23);
        } else {
            drawTextAt(dc, L"还没有分析", x + scale(56), y, width - scale(56), scale(20), g_fontSmall,
                       kMuted, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
            y += scale(23);
        }
    }
    y += scale(4);
    line(dc, x, y, x + width, y, RGB(58, 66, 80));
    y += scale(6);

    // 当前分值: what the board is worth if the game ended now.  When the board is
    // full that is the number already on the result row, so it is not said twice.
    if (!g_position.gameOver()) {
        drawTextAt(dc, L"当前分值", x, y, scale(76), scale(22), g_fontSmall, kMuted,
                   DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        const double total = g_position.finalScore(g_aValue);
        drawTextAt(dc, signedDecimal(total), x + scale(76), y, width - scale(76), scale(22),
                   g_fontBig, scoreColour(total), DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
        y += scale(26);
    }

    // The chart is pinned to the bottom of the panel and is at most square: a
    // panel-shaped box made it tall and thin, so 54 moves were crushed into 264 px
    // of width and the curves lived in a column.  Nothing above it decides where it
    // starts -- whether a position has an analysis changes the rows above, not the
    // chart, which used to grow or shrink with them.
    const int chartBottom = box.bottom - scale(12);
    const int chartHeight = std::min(chartBottom - y, width);
    if (chartHeight >= scale(48)) {
        const RECT chart{x, chartBottom - chartHeight, x + width, chartBottom};
        drawChart(dc, chart);
    }
}

// ---------------------------------------------------------------------------
// Right panel: the record tree
// ---------------------------------------------------------------------------
void drawRecordTree(HDC dc, const Layout& layout) {
    const RECT& box = layout.right;
    roundRect(dc, box, scale(12), kPanel);
    drawTextAt(dc, L"棋谱", box.left + scale(12), box.top + scale(8), scale(60), scale(20),
               g_fontSmall, kMuted, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    const std::wstring count = std::to_wstring(g_record.depth(g_record.current())) + L" / " +
                               std::to_wstring(g_record.count() - 1);
    drawTextAt(dc, count, box.right - scale(60), box.top + scale(8), scale(48), scale(20),
               g_fontSmall, kMuted, DT_RIGHT | DT_VCENTER | DT_SINGLELINE);

    const TreeLayout tree = computeTreeLayout(layout, g_treeScroll);
    // Clip: a long game must not paint over the panel's border.
    HRGN clip = CreateRectRgn(box.left + 1, box.top + scale(30), box.right - 1, box.bottom - 1);
    SelectClipRgn(dc, clip);

    const std::vector<int> path = g_record.line(g_record.current());
    const auto onPath = [&](int id) { return std::find(path.begin(), path.end(), id) != path.end(); };
    for (const TreeCell& cell : tree.cells) {
        if (cell.box.bottom < box.top + scale(30)) continue;
        if (cell.box.top > box.bottom) break;
        const RecordNode& node = g_record.node(cell.node);
        const bool selected = cell.node == g_record.current();
        const bool trunk = onPath(cell.node);
        const int height = cell.box.bottom - cell.box.top;
        if (selected) {
            roundRect(dc, cell.box, scale(3), kPanelSoft, kGold);
        } else if (trunk) {
            roundRect(dc, cell.box, scale(3), kPanelDeep);
        }
        // What the move did to the mover's own numbers: a small block on the left
        // of the row, never the row's own colour.  A fill reads as "this row is
        // tagged", a block reads as "this move scored x", and it stays visible
        // under the selection, which is exactly when you are looking at the move in
        // question.  Against a human it is off: a colour that says which moves were
        // good is an evaluation, and the opponent is the machine.  Between two
        // machines there is nobody to help, so it stays.
        MoveVerdict verdict;
        const bool hasVerdict = showsAnalysisNow() && !searchDisplay() && node.parent >= 0 &&
                                moveVerdict(g_record.node(node.parent), node, &verdict);
        if (hasVerdict) {
            // A clear gain is a find (blue): the position turned out better than the
            // search before it believed.  Everything else is a cost, read from the
            // win rate and the margin at once and coloured by the worse of them.
            const COLORREF tint = verdictColour(verdict);
            const int inset = scale(1);
            RECT dash{cell.box.left + scale(1), cell.box.top + inset,
                      cell.box.left + scale(5), cell.box.bottom - inset};
            roundRect(dc, dash, scale(1), tint);
        }
        const int textLeft = cell.box.left + scale(6);
        int numberLeft = textLeft;   // where this row's ply number starts, for the elbow
        if (cell.node != g_record.root()) {
            // The ply number, so a row tells you where in the game it is.
            const std::wstring ply = std::to_wstring(g_record.depth(cell.node));
            drawTextAt(dc, ply, textLeft, cell.box.top, scale(24), height, g_fontSmall,
                       cell.variation ? RGB(120, 126, 138) : kMuted,
                       DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
            // The numbers are right-aligned in their column, so its width is what
            // says where the elbow belongs: the two are one token ("⌞24").
            SIZE extent{};
            HGDIOBJ oldFont = SelectObject(dc, g_fontSmall);
            GetTextExtentPoint32W(dc, ply.c_str(), static_cast<int>(ply.size()), &extent);
            SelectObject(dc, oldFont);
            numberLeft = textLeft + scale(24) - extent.cx;
        }
        if (cell.variation) {
            // A small elbow at the left of the number, nothing more: "⌞24".  Its top
            // end stops at the row's own top edge, i.e. right under the number of the
            // row it hangs from, so the branch and the move above are read together.
            // A vertical running up through the rows in between made which row the
            // branch belonged to anyone's guess, which is why there is none.
            const int tickX = numberLeft - scale(5);
            const int bottom = cell.box.top + height / 2;
            const COLORREF tick = RGB(112, 122, 140);
            line(dc, tickX, cell.box.top, tickX, bottom, tick);
            line(dc, tickX, bottom, numberLeft - scale(2), bottom, tick);
        }
        const std::wstring label =
            cell.node == g_record.root() ? std::wstring(L"起") : moveLabel(node.move);
        drawTextAt(dc, label, textLeft + scale(28), cell.box.top, cell.box.right - textLeft - scale(30),
                   height, g_fontSmall,
                   selected ? kText : (trunk ? RGB(226, 231, 240) : kMuted),
                   DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        if (node.analysis.valid && node.analysis.proven && node.analysis.hasScore) {
            filledCircle(dc, cell.box.right - scale(8), cell.box.top + height / 2, scale(2), kGold);
        }
    }
    SelectClipRgn(dc, nullptr);
    DeleteObject(clip);
}

// ---------------------------------------------------------------------------
// Bottom bar
// ---------------------------------------------------------------------------
// How wide the text is in a given font: the players strip is laid out from the
// right edge, so every part of it needs its own width before it is drawn.
int textWidth(HDC dc, const std::wstring& text, HFONT font) {
    HGDIOBJ previous = SelectObject(dc, font);
    SIZE extent{};
    GetTextExtentPoint32W(dc, text.c_str(), static_cast<int>(text.size()), &extent);
    SelectObject(dc, previous);
    return extent.cx;
}

// A name that does not fit is cut at its end, not in its middle: a model file name
// leads with what identifies it -- the shape, then the training steps -- while the
// data size and the ".bin" at the end say the least of it.
std::wstring ellipsizeTail(HDC dc, const std::wstring& text, HFONT font, int width) {
    if (width <= 0) return std::wstring();
    if (textWidth(dc, text, font) <= width) return text;
    std::wstring best = L"…";
    std::size_t low = 0;
    std::size_t high = text.size();
    while (low <= high) {
        const std::size_t keep = (low + high) / 2;
        std::wstring candidate = text.substr(0, keep) + L"…";
        if (textWidth(dc, candidate, font) <= width) {
            best = candidate;
            low = keep + 1;
        } else {
            if (keep == 0) break;
            high = keep - 1;
        }
    }
    return best;
}

// Who plays red and who plays black, right-aligned: [red block] vs [black block].
// The blocks carry the sides' colours, so nothing here is labelled in words, and
// the side to move is the block with the gold outline -- which is also what is
// happening ("red is thinking") while the other side waits.
// The names come from the record, which saves them: a game re-opened from a file
// shows its players too, and a record that never said draws nothing.
void drawPlayers(HDC dc, const Layout& layout, int top) {
    const int height = scale(20);
    const int gap = scale(6);
    int right = layout.bottom.right - scale(16);
    const int vsWidth = textWidth(dc, L"vs", g_fontSmall) + scale(6);
    // The row of pieces ends at scale(474) on this same line; the strip must not
    // grow into it, so what is left of the bar is split between the two blocks.
    // They matter more than anything else that could sit on this row -- so they
    // take the room first and the row ends where they end.
    const int leftLimit = scale(482);
    const int blockMax = std::clamp((right - leftLimit - vsWidth - 2 * gap) / 2, scale(56),
                                    scale(320));
    const bool live = g_game.phase == GamePhase::Playing;
    const auto block = [&](const std::wstring& text, COLORREF fill, COLORREF border,
                           bool toMove) {
        const std::wstring full = text.empty() ? std::wstring(L"—") : text;
        const int width = std::min(blockMax, textWidth(dc, full, g_fontSmall) + scale(16));
        right -= width;
        const RECT box{right, top, right + width, top + height};
        roundRect(dc, box, scale(4), fill, toMove ? kGold : border, toMove ? 2 : 1);
        const std::wstring shown = ellipsizeTail(dc, full, g_fontSmall, width - scale(12));
        drawTextAt(dc, shown, box.left + scale(6), top, width - scale(12), height, g_fontSmall,
                   kText, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        right -= gap;
    };
    block(widenUtf8(g_record.blackName()), RGB(26, 28, 34), RGB(104, 110, 122),
          live && g_position.sideToMove() == Player::Black);
    {
        right -= vsWidth;
        drawTextAt(dc, L"vs", right, top, vsWidth, height, g_fontSmall, kMuted,
                   DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        right -= gap;
    }
    block(widenUtf8(g_record.redName()), kRed, kRedSoft,
          live && g_position.sideToMove() == Player::Red);
}

void drawBottomBar(HDC dc, const Layout& layout, const Chrome& chrome) {
    fillRectColor(dc, layout.bottom, kPanel);
    line(dc, 0, layout.bottom.top, layout.bottom.right, layout.bottom.top, RGB(48, 54, 65));

    const int barTop = layout.bottom.top;
    // A value with its two buttons.  It is a number the game is scored by, so it
    // stays visible, but it is not a headline.
    const int aRow = barTop + scale(21);
    drawTextAt(dc, L"A值", scale(16), aRow, scale(34), scale(21), g_fontSmall, kMuted,
               DT_LEFT | DT_VCENTER | DT_SINGLELINE);
    drawTextAt(dc, signedValue(g_aValue), scale(50), aRow, scale(44), scale(21), g_fontUi, kGold,
               DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
    roundRect(dc, chrome.aMinus, scale(4), kPanelSoft, RGB(68, 75, 88));
    roundRect(dc, chrome.aPlus, scale(4), kPanelSoft, RGB(68, 75, 88));
    drawTextAt(dc, L"−", chrome.aMinus.left, chrome.aMinus.top,
               chrome.aMinus.right - chrome.aMinus.left, chrome.aMinus.bottom - chrome.aMinus.top,
               g_fontUi, kText);
    drawTextAt(dc, L"+", chrome.aPlus.left, chrome.aPlus.top, chrome.aPlus.right - chrome.aPlus.left,
               chrome.aPlus.bottom - chrome.aPlus.top, g_fontUi, kText);

    for (int side = 0; side < 2; ++side) {
        const Player player = side == 0 ? Player::Red : Player::Black;
        const int rowY = chrome.chips[side][0].top;
        drawTextAt(dc, side == 0 ? L"红" : L"黑", scale(168), rowY, scale(18), scale(21),
                   g_fontSmall, side == 0 ? kRedSoft : kMuted,
                   DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        const bool active = g_position.sideToMove() == player && humanToMove();
        for (int n = 1; n <= 9; ++n) {
            RECT chip = chrome.chips[side][n - 1];
            const int remain = g_position.remaining(player, n);
            const bool selected = active && n == g_selected;
            roundRect(dc, chip, scale(4), remain > 0 ? kPanelSoft : kPanelDeep,
                      selected ? kGold : RGB(58, 64, 76), selected ? 2 : 1);
            // The number, then how many of it are left as a superscript: "9³" means
            // three nines still in hand.  Without the count the only signal was a
            // dimmed chip, which reads as "used" but not as "one left".
            const COLORREF numberColour = remain > 0
                                              ? (side == 0 ? RGB(240, 179, 163) : RGB(215, 220, 230))
                                              : RGB(94, 99, 109);
            const int chipWidth = chip.right - chip.left;
            const int chipHeight = chip.bottom - chip.top;
            // Draw the digit and its count as one group ("9³"), not as two columns:
            // the digit right-aligned to 58% of the chip, the count left-aligned
            // right after it and raised, which is what a superscript is.
            const int digitRight = chip.left + (chipWidth * 62) / 100;
            drawTextAt(dc, std::to_wstring(n), chip.left, chip.top, digitRight - chip.left,
                       chipHeight, g_fontSmall, numberColour,
                       DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
            drawTextAt(dc, std::to_wstring(remain), digitRight, chip.top + scale(2),
                       scale(12), scale(11), g_fontTiny,
                       remain > 0 ? mixColor(numberColour, kPanelSoft, 0.15) : RGB(94, 99, 109),
                       DT_LEFT | DT_TOP | DT_SINGLELINE);
        }
    }

    const std::wstring ply = L"第 " + std::to_wstring(g_position.ply()) + L" 手";
    drawTextAt(dc, ply, layout.bottom.right - scale(120), barTop + scale(11), scale(100), scale(20),
               g_fontSmall, kMuted, DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
    // During a game the left panel is gone, so this is the only place that says
    // what the position is worth.
    if (g_game.phase == GamePhase::Playing) {
        // 当前分值: what the board is worth as it stands -- board score plus the A
        // value, which the rules decide.  The panel that carries it is not drawn
        // during a game, but this number is not advice: it is the position, and a
        // player has to know what the position is worth.
        const double total = g_position.finalScore(g_aValue);
        drawTextAt(dc, L"当前分值", layout.bottom.right - scale(392), barTop + scale(11),
                   scale(196), scale(20), g_fontSmall, kMuted,
                   DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
        drawTextAt(dc, signedDecimal(total), layout.bottom.right - scale(190), barTop + scale(9),
                   scale(64), scale(24), g_fontBig, scoreColour(total),
                   DT_RIGHT | DT_VCENTER | DT_SINGLELINE);
    }

    // Second row: who is playing, right-aligned.  The strip is drawn from the
    // record, so it is there while a game runs, when it ends, and when a saved game
    // is opened.
    if (!g_record.redName().empty() || !g_record.blackName().empty()) {
        drawPlayers(dc, layout, barTop + scale(30));
    }
}

void paintAll(HDC dc, const RECT& client) {
    fillRectColor(dc, client, kBackground);
    Layout layout = computeLayout(g_hwnd);
    const Chrome chrome = computeChrome(layout);
    const auto& analysis = currentAnalysis();
    // A position that carries an analysis shows it, engine running or not: a
    // record saved with numbers is the case this rule is for.  Against a human, a
    // game's analysis is in the record all the same -- only not on screen; between
    // two engines it is exactly what the panel is there to watch.
    const auto rankedCells = (analysis.valid && showsAnalysisNow() && !searchDisplay())
                                 ? rankAnalysisCells(analysis, g_position)
                                 : std::vector<int>{};
    drawBoard(dc, layout, rankedCells);
    if (layout.analysisPanel) drawLeftPanel(dc, layout, rankedCells);
    drawRecordTree(dc, layout);
    drawBottomBar(dc, layout, chrome);
    drawHoverMoveDetails(dc, client);
}

void refresh(bool immediate) {
    InvalidateRect(g_hwnd, nullptr, FALSE);
    if (immediate) UpdateWindow(g_hwnd);
}

// ---------------------------------------------------------------------------
// Game actions
// ---------------------------------------------------------------------------
void syncGameMenu() {
    if (!g_gameMenu) return;
    const bool playing = g_game.phase == GamePhase::Playing;
    // Resigning is a human's way out; in a game between two engines there is
    // nobody to resign.
    const bool resignable = playing && g_game.kind == GameKind::HumanVsAi;
    EnableMenuItem(g_gameMenu, ID_GAME_RESIGN, MF_BYCOMMAND | (resignable ? MF_ENABLED : MF_GRAYED));
    EnableMenuItem(g_gameMenu, ID_GAME_END, MF_BYCOMMAND | (playing ? MF_ENABLED : MF_GRAYED));
}

void resetGame() {
    g_record = GameRecord();
    g_game = GameSession();
    g_recordDirty = false;
    clearAnalysisState();
    g_treeScroll = 0;
    g_selected = 1;
    g_hoverCell = -1;
    g_hoverOwnershipMaps.clear();
    g_hoverOwnershipMapsKey = 0;
    g_hoverAsked = Move{};
    g_hoverAskedKey = 0;
    g_thinking = false;
    g_enginePending = false;
    rebuildPosition();
    syncGameMenu();
    if (g_engineChoice != EngineChoice::Off && g_engineReady) syncEnginePosition();
    refresh(true);
}

// 文件 → 新棋谱: the record is replaced, so a game in progress is finished first --
// a game that was abandoned is still a game, and its record is still worth keeping.
void newGame() {
    // 新棋谱 replaces the record an automatic run is walking.
    stopAutoAnalysis();
    endGame(GameEnd::Abandon);
    if (!confirmDiscard()) return;
    resetGame();
}

void setAValue(double value) {
    const double adjusted = normalizeAValue(value);
    if (adjusted == g_aValue) return;
    // A is part of the analysis the run is producing: every number it has written
    // so far was computed with the old value, and the engine's tree is rebuilt.
    const bool stoppedRun = g_auto.active;
    stopAutoAnalysis();
    g_aValue = adjusted;
    saveSettings();
    if (g_engineChoice != EngineChoice::Off && g_engineReady) {
        sendEngine("set_a " + formatAValue(g_aValue));
        syncEnginePosition();
    }
    // The run the change ended is the fact worth the status line; the resync is
    // how it was done.
    if (stoppedRun) g_engineMessage = L"自动分析已停止";
    refresh();
}

// 分析 → ownership: choose what the board paints of who owns each cell.  The
// engine computes the predicted map only while that mode is on (it is one more
// network forward per position), so the switch is also what tells it to pay.
void setOwnershipMode(OwnershipMode mode) {
    // A search-only engine has no per-cell prediction to show.  Its `Current`
    // mode is not the engine's map at all -- it is the position's own score, which
    // the window can compute -- so it stays available; only `Predicted` needs a
    // map the traditional engine never publishes.
    if (searchDisplay()) {
        if (mode == OwnershipMode::Predicted) {
            g_engineMessage = L"传统引擎没有预测 ownership；可显示当前 ownership 或关闭";
            refresh();
            return;
        }
        if (g_ownership == mode) return;
        g_ownership = mode;
        saveSettings();
        syncOwnershipMenu();
        refresh();
        return;
    }
    if (mode == OwnershipMode::Predicted && g_engineChoice != EngineChoice::Off && g_engineReady &&
        !g_engineOwnership) {
        // An engine or a model without the head: saying so is the whole answer.
        g_engineMessage =
            L"这个模型没有 ownership：需要 gen_022 之后、带 3 分类头的权重";
        refresh();
        return;
    }
    if (g_ownership == mode) return;
    const bool wasWanted = g_ownership == OwnershipMode::Predicted;
    const bool wants = mode == OwnershipMode::Predicted;
    g_ownership = mode;
    saveSettings();
    if (wants != wasWanted && g_engineChoice != EngineChoice::Off && g_engineReady) {
        // A hovered move is only news while the map is drawn.  Switching off also
        // tells the engine to stop answering for it; switching on re-asks on the
        // next pointer move.
        g_hoverAsked = Move{};
        g_hoverAskedKey = 0;
        g_hoverReportId.clear();
        if (!wants) sendEngine("set_hover none");
        sendEngine(wants ? "set_ownership 1" : "set_ownership 0");
        // The numbers on screen were computed before the switch, so they carry no
        // map.  A running search delivers one in its next snapshot; a paused or
        // finished one has to be asked again, and that is what the switch does.
        if (wants) {
            const auto& cached = currentAnalysis();
            if (!(cached.valid && cached.hasOwnership)) requestFilledSnapshot();
        }
    }
    syncOwnershipMenu();
    refresh();
}

void syncOwnershipMenu() {
    if (!g_analyseMenu) return;
    const bool search = searchDisplay();
    EnableMenuItem(g_analyseMenu, ID_OWNERSHIP_OFF, MF_BYCOMMAND | MF_ENABLED);
    EnableMenuItem(g_analyseMenu, ID_OWNERSHIP_CURRENT, MF_BYCOMMAND | MF_ENABLED);
    // Predicted needs a per-cell map.  A traditional search never sends one, so
    // the item stays visible but greyed instead of pretending to be a choice.
    EnableMenuItem(g_analyseMenu, ID_OWNERSHIP_PREDICTED,
                   MF_BYCOMMAND | (search ? MF_GRAYED : MF_ENABLED));
    int id = ID_OWNERSHIP_OFF;
    if (g_ownership == OwnershipMode::Current) id = ID_OWNERSHIP_CURRENT;
    else if (g_ownership == OwnershipMode::Predicted) id = ID_OWNERSHIP_PREDICTED;
    CheckMenuRadioItem(g_analyseMenu, ID_OWNERSHIP_OFF, ID_OWNERSHIP_PREDICTED, id, MF_BYCOMMAND);
}

// Takes the hovered move's ownership map out of whichever analysis answers for
// it -- the stream while a search runs, or the answer to a background report --
// and keeps it under that move's cell.  The pointer may have moved on by the time
// the line arrives; the cache is per cell, so the map is still there when the
// pointer comes back.  Changing the hovered cell never invalidates a cached map.
void noteHoverOwnership(const EngineAnalysisView& view) {
    if (!view.hoverMove.valid() || !view.hasHoverOwnership) return;
    if (g_hoverOwnershipMapsKey != g_position.key()) {
        g_hoverOwnershipMaps.clear();
        g_hoverOwnershipMapsKey = g_position.key();
    }
    g_hoverOwnershipMaps[view.hoverMove.cell] = view.hoverOwnership;
    refresh();
}

// Tells the engine which move the pointer is on, so every analysis it publishes
// afterwards carries that move's ownership map.  The map is cached per cell as
// soon as it arrives; nothing here reads an answer or waits for one.  While a
// search runs the stream brings it.  An idle engine publishes nothing by itself,
// so one background `report` is sent -- its `info` updates the same cache when it
// lands, and the window carries on drawing whatever it already had.
//
// The Ctrl-hover number card does not come through here: every analysis snapshot
// already carries the numbers of each cell it publishes (cells[].numbers).
void pumpHoverOwnership() {
    // The single place that writes set_hover carries the capability gate itself: an
    // engine without the ownership map (the ONNX front end, an old binary, a model
    // without the head) has no set_hover command to receive it.
    const bool wantsOwnership = g_ownership == OwnershipMode::Predicted && g_engineOwnership;
    if (!wantsOwnership && !g_hoverAsked.valid()) return;
    if (g_engineChoice == EngineChoice::Off || !g_engineClient.running() || !g_engineReady) return;
    const CellAnalysisView* mark = hoveredMark();
    const Move move = (wantsOwnership && mark && mark->move.valid()) ? mark->move : Move{};
    if (move == g_hoverAsked && g_hoverAskedKey == g_position.key()) return;
    g_hoverAsked = move;
    g_hoverAskedKey = g_position.key();
    sendEngine(move.valid() ? "set_hover " + squareName(move.cell) + " " +
                                  std::to_string(static_cast<int>(move.number))
                            : std::string("set_hover none"));
    refresh();
    // A running search streams the map with its next analysis.  An idle engine has
    // to be asked once; the answer is an ordinary analysis line that updates the
    // cache when it comes in, never something the window sits and waits for.
    if (!wantsOwnership || !move.valid() || g_position.gameOver()) return;
    if (g_enginePending || g_silentAnalysis || g_auto.active || g_snapshot) return;
    if (g_analysisOn && !g_analysisFinished) return;
    const std::string id = std::to_string(++g_commandId);
    g_commandLabels[id] = "hover";
    if (!sendEngine(id + " report")) {
        g_commandLabels.erase(id);
        return;
    }
    g_hoverReportId = id;
}

void selectNumber(int number) {
    if (!humanToMove() || g_thinking) return;
    if (number < 1 || number > 9) return;
    if (g_position.remaining(g_position.sideToMove(), number) <= 0) return;
    g_selected = number;
    refresh();
}

void needEngine(const wchar_t* detail) {
    g_thinking = false;
    g_engineMessage = detail ? detail : L"引擎没有在运行：在 引擎 菜单里换一个，或 对局 → 结束对局";
    refresh();
}

// The engine's move.  It only ever happens inside a game: outside one the window
// is a review surface and moves come from the mouse.  In analysis mode the window
// plays what the final numbers point at; in genmove mode the engine answers with a
// move and the window keeps no numbers at all for that position.
void maybeAiMove() {
    if (!aiToMove() || g_thinking || g_enginePending) return;
    // A game between two engines has its own two processes and its own budget per
    // side; nothing here applies to it.
    if (g_game.kind == GameKind::AiVsAi) {
        aiGameStep();
        return;
    }
    if (g_engineChoice != EngineChoice::Off && g_engineReady && g_engineClient.running()) {
        g_thinking = true;
        g_engineMessage = L"引擎思考中…";
        sendEngine("stop");
        g_analysisFinished = false;
        g_snapshot = false;
        g_analysisNode = g_record.current();
        g_analysisId = std::to_string(++g_commandId);
        g_gameStopPending = false;
        const bool byTime = g_game.budget == SideBudget::TimeMs;
        const std::string turn = g_position.sideToMove() == Player::Red ? "red" : "black";
        if (g_game.analysisMode) {
            // An analysis the window has to stop itself: `analyze` has no clock, so
            // a time budget is a deadline here, and the numbers are final when the
            // reply says so.
            g_analysisOn = true;
            g_gameDeadline =
                byTime ? GetTickCount() + std::max(50, g_game.timeMs) : 0;
            sendEngine(g_analysisId + " analyze " + turn + " " +
                       std::to_string(byTime ? 0 : std::max(1, g_game.visits)));
        } else {
            // genmove: the numbers are not kept.  This is the mode where the
            // position the engine thought about has no analysis afterwards.
            g_analysisOn = false;
            g_analysisNode = -1;
            g_gameDeadline = 0;
            g_enginePending = true;
            g_pendingReplyId = g_analysisId;
            if (byTime) sendEngine("set_time " + std::to_string(std::max(1000, g_game.timeMs)));
            sendEngine(g_pendingReplyId + " genmove " + turn + " " +
                       std::to_string(byTime ? 0 : std::max(1, g_game.visits)));
        }
        refresh(true);
        return;
    }
    needEngine(nullptr);
}

// The analysis-mode move is over: play what it concluded.  The reply that ends the
// search (done, or the stopped the deadline asked for) calls this; the move is the
// same one the panel would put first.
void humanGamePlayBest() {
    g_thinking = false;
    g_analysisOn = false;
    g_gameDeadline = 0;
    if (g_game.phase != GamePhase::Playing || g_game.kind != GameKind::HumanVsAi) return;
    if (g_position.gameOver()) {
        endGame(GameEnd::Stones);
        return;
    }
    Move move = analysisChoice();
    if (!move.valid() && g_position.mustPass()) move = Move(kPassCell, kPassNumber);
    if (!move.valid()) {
        g_engineMessage = L"引擎没有给出可走的着法";
        g_game.note = L"没有着法";
        endGame(GameEnd::Abandon);
        return;
    }
    g_engineMessage = L"引擎已落子";
    recordMove(move, g_position.sideToMove());
    refresh();
}

// ---------------------------------------------------------------------------
// The game's record, and the end of the game
// ---------------------------------------------------------------------------
std::wstring localStamp() {
    SYSTEMTIME now{};
    GetLocalTime(&now);
    wchar_t text[32]{};
    std::swprintf(text, 32, L"%04u-%02u-%02u %02u-%02u-%02u", now.wYear, now.wMonth, now.wDay,
                  now.wHour, now.wMinute, now.wSecond);
    return text;
}

// Finished games go into one folder next to the program, one file per game.  The
// name is the start time, the side the user played and the result, so the folder
// reads as a list of games and sorting by name sorts by date.
std::wstring gamesFolder() {
    const std::string dir = exeDirectory();
    return dir.empty() ? std::wstring(L"对局") : widenAnsi(dir) + L"/对局";
}

std::wstring gameRecordName() {
    if (g_game.kind == GameKind::AiVsAi) {
        // Nobody played a colour here, so the side the user "had" says nothing;
        // what identifies the file is that two engines played it.
        return g_game.stamp + L" AI对局 " + outcomeText(g_game.result);
    }
    const wchar_t* side = g_game.human == Player::Red ? L"执红" : L"执黑";
    return g_game.stamp + L" " + side + L" " + outcomeText(g_game.result);
}

// A record is either the whole thing or not there at all, and the window has to
// know which.  Both calls can fail: a full disk often reports only from the flush
// inside `fclose`, after `fwrite` has already returned the full count, so the old
// "fwrite; fclose; return true" told the user the game was saved when the file was
// empty or cut in half.  The text goes to `<path>.part` first and is renamed into
// place, which also keeps a failed save from leaving a truncated .syp under the
// real name for the next 载入棋谱 to trip over.
bool writeTextFile(const std::wstring& path, const std::string& text, std::wstring* errorOut) {
    const std::wstring part = path + L".part";
    std::FILE* handle = shuyi::fopenUtf8(narrowUtf8(part), "wb");
    if (!handle) {
        if (errorOut) *errorOut = L"无法写入 " + path;
        return false;
    }
    const bool wrote = std::fwrite(text.data(), 1, text.size(), handle) == text.size();
    const bool closed = std::fclose(handle) == 0;
    if (wrote && closed && MoveFileExW(part.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        return true;
    }
    if (errorOut) {
        *errorOut = wrote && closed ? L"无法保存到 " + path
                                    : L"写入失败（磁盘已满或设备错误）： " + path;
    }
    DeleteFileW(part.c_str());
    return false;
}

bool saveGameRecord(std::wstring* pathOut, std::wstring* errorOut) {
    const std::wstring path = gamesFolder() + L"/" + gameRecordName() + L".syp";
    if (pathOut) *pathOut = path;
    CreateDirectoryW(gamesFolder().c_str(), nullptr);
    const std::string text = g_record.save(g_ruleset);
    return writeTextFile(path, text, errorOut);
}

// Ends the game -- however it ended -- and puts the record away.  The result lives
// in the session, not only in the position: a resignation leaves the board
// perfectly playable, and 结束对局 leaves it unfinished, so `position.gameOver()`
// cannot answer "who won".
void endGame(GameEnd reason, bool notify) {
    if (g_game.phase != GamePhase::Playing) return;
    g_game.phase = GamePhase::Finished;
    g_game.finalNode = g_record.current();
    if (reason == GameEnd::Resign) {
        g_game.result = g_game.human == Player::Red ? Outcome::BlackWin : Outcome::RedWin;
        g_game.note = L"认输";
    } else if (g_position.gameOver()) {
        g_game.result = g_position.outcome(g_aValue);
        g_game.note.clear();
    } else {
        const double value = g_position.finalScore(g_aValue);
        g_game.result =
            value > 0.0 ? Outcome::RedWin : (value < 0.0 ? Outcome::BlackWin : Outcome::Draw);
        g_game.note = L"结束对局";
    }
    g_silentAnalysis = false;
    g_analysisOn = false;
    g_analysisFinished = false;
    g_analysisNode = -1;
    g_enginePending = false;
    g_pendingReplyId.clear();
    g_thinking = false;
    sendEngineStopIfRunning();
    if (g_game.kind == GameKind::AiVsAi) {
        // The game's two processes have no further use, and the review engine is
        // the one the window needs back -- on the position the game ended on, so
        // Space and the panel work again.
        stopAiEngines();
        if (g_engineChoice != EngineChoice::Off) {
            g_engineReady = false;
            startEngineProcess();
        }
    }
    syncGameMenu();
    g_engineMessage = L"对局结束";
    if (notify) {
        std::wstring path;
        std::wstring error;
        // A game has at least one move: the empty record is not worth a file.
        const bool saved = g_record.count() > 1 && saveGameRecord(&path, &error);
        if (saved) g_recordDirty = false;
        std::wstring text = outcomeText(g_game.result);
        if (!g_game.note.empty()) text += L"（" + g_game.note + L"）";
        text += L"。";
        if (g_record.count() > 1) {
            text += L"\n\n";
            text += saved ? L"棋谱和分析已保存到：\n" + path : error;
        }
        MessageBoxW(g_hwnd, text.c_str(), L"对局结束", MB_OK | MB_ICONINFORMATION);
    }
    refresh(true);
}

// ---------------------------------------------------------------------------
// 新建人机对局
//
// The one dialog in the window that asks more than one question, because the
// answers only make sense together: which engine, how much time it may spend on
// a move, which side the user takes, and whether this is a new game or a
// continuation of the position on screen.
// ---------------------------------------------------------------------------
HWND g_gameWnd = nullptr;
HWND g_gameEngineBox = nullptr;
HWND g_gameVisitsBox = nullptr;
HWND g_gameUnitBox = nullptr;
HWND g_gameRedRadio = nullptr;
HWND g_gameBlackRadio = nullptr;
HWND g_gameAnalysisRadio = nullptr;
HWND g_gameGenmoveRadio = nullptr;
HWND g_gameFromHereCheck = nullptr;
// Remembered between games: analysis is the mode that leaves a usable record.
bool g_gameAnalysisMode = true;
// Remembered between games: a second game usually wants the same kind of budget.
SideBudget g_gameBudget = SideBudget::Visits;
int g_gameTimeSec = 1;
// Parallel to the combo box's entries: entry 0 is plain MCTS, then one per model.
// One row of an engine combo box.  The traditional engine's modes are four
// separate rows because the mode is part of what the side is, not a submenu of
// a running process.
struct EngineMenuItem {
    EngineChoice choice = EngineChoice::Mcts;
    std::string model;
    ProbMode probMode = ProbMode::V5;
};
std::vector<EngineMenuItem> g_gameEngineItems;

void closeGameDialog() {
    if (!g_gameWnd) return;
    EnableWindow(g_hwnd, TRUE);
    DestroyWindow(g_gameWnd);
    g_gameWnd = nullptr;
    g_gameEngineBox = nullptr;
    g_gameVisitsBox = nullptr;
    g_gameUnitBox = nullptr;
    g_gameRedRadio = nullptr;
    g_gameBlackRadio = nullptr;
    g_gameAnalysisRadio = nullptr;
    g_gameGenmoveRadio = nullptr;
    g_gameFromHereCheck = nullptr;
    g_gameEngineItems.clear();
    SetForegroundWindow(g_hwnd);
    refresh();
}

void startGame(const SidePlan& plan, Player human, bool fromHere, bool analysisMode) {
    // A game owns the board and the engine: an automatic run has no place in it.
    stopAutoAnalysis();
    if (!fromHere) resetGame();
    // The rules decide what a game is: no ruleset switch once it is running.
    g_game = GameSession();
    g_game.phase = GamePhase::Playing;
    g_game.human = human;
    g_game.analysisMode = analysisMode;
    g_game.visits = std::max(1, plan.visits);
    g_game.budget = plan.budget;
    g_game.timeMs = std::max(1000, plan.timeMs);
    g_game.stamp = localStamp();
    if (plan.choice == EngineChoice::MctsNn) g_nnModelPath = plan.model;
    const bool modeChanged = plan.choice == EngineChoice::Prob && g_probMode != plan.probMode;
    if (plan.choice == EngineChoice::Prob) g_probMode = plan.probMode;
    const bool running = g_engineChoice == plan.choice && g_engineReady &&
                         g_engineClient.running() &&
                         (plan.choice != EngineChoice::MctsNn || g_nnModelPath == plan.model) &&
                         !modeChanged;
    if (!running) {
        setEngineChoice(plan.choice);
        if (!g_engineReady) {
            // The game never started; the dialog already said why.
            g_game = GameSession();
            syncGameMenu();
            refresh(true);
            return;
        }
    }
    clearAnalysisState();
    g_engineMessage = L"对局开始";
    // Who is playing goes into the record: the bottom bar reads it from there, and
    // the saved file keeps it, so a game re-opened next week still says who sat on
    // which side.
    {
        const std::wstring engineName = engineSideName(plan.choice, plan.model, plan.probMode);
        const std::wstring redName = human == Player::Red ? std::wstring(L"你") : engineName;
        const std::wstring blackName = human == Player::Red ? engineName : std::wstring(L"你");
        g_record.setPlayers(narrowUtf8(redName), narrowUtf8(blackName));
    }
    syncGameMenu();
    if (g_engineClient.running()) syncEnginePosition();
    refresh(true);
    if (aiToMove()) maybeAiMove();
    else startSilentAnalysis();
}

// Two machines play; nobody sits at the board.  Both engines are configured
// before the record is touched, because a side that cannot start is a dialog
// error, not a game that stops after one move.
void startAiGame(const SidePlan& red, const SidePlan& black, bool analysisMode, bool fromHere) {
    stopAutoAnalysis();
    if (g_game.phase == GamePhase::Playing) endGame(GameEnd::Abandon);
    stopEngineProcess();
    std::wstring error;
    const bool redStarted = startAiEngine(0, red, &error);
    const bool blackStarted = redStarted && startAiEngine(1, black, &error);
    if (!redStarted || !blackStarted) {
        stopAiEngines();
        if (g_engineChoice != EngineChoice::Off) startEngineProcess();
        MessageBoxW(g_hwnd, error.c_str(), L"新建 AI 对局", MB_OK | MB_ICONERROR);
        return;
    }
    if (!fromHere) resetGame();
    g_game = GameSession();
    g_game.kind = GameKind::AiVsAi;
    g_game.phase = GamePhase::Playing;
    g_game.analysisMode = analysisMode;
    g_game.red = red;
    g_game.black = black;
    g_game.stamp = localStamp();
    clearAnalysisState();
    g_record.setPlayers(narrowUtf8(engineSideName(red.choice, red.model, red.probMode)),
                        narrowUtf8(engineSideName(black.choice, black.model, black.probMode)));
    syncAiBoards();
    syncGameMenu();
    g_engineMessage = L"AI 对局开始";
    refresh(true);
    aiGameStep();
}

void acceptGameDialog() {
    if (!g_gameWnd) return;
    int index = static_cast<int>(SendMessageW(g_gameEngineBox, CB_GETCURSEL, 0, 0));
    if (index < 0 || index >= static_cast<int>(g_gameEngineItems.size())) index = 0;
    // Copy: closing the dialog drops the list.
    const EngineMenuItem engine = g_gameEngineItems[static_cast<std::size_t>(index)];

    wchar_t buffer[32]{};
    GetWindowTextW(g_gameVisitsBox, buffer, 32);
    wchar_t* end = nullptr;
    long amount = std::wcstol(buffer, &end, 10);
    // The unit says what the number counts; without it the same "1000" is either a
    // strong move or a ten-minute one.
    const bool byTime = SendMessageW(g_gameUnitBox, CB_GETCURSEL, 0, 0) == 1;
    if (end == buffer) amount = byTime ? g_gameTimeSec : g_playVisits;
    SidePlan plan;
    plan.choice = engine.choice;
    plan.model = engine.model;
    plan.probMode = engine.probMode;
    if (byTime) {
        plan.budget = SideBudget::TimeMs;
        plan.timeMs = static_cast<int>(std::clamp<long>(amount, 1, kMaxTimeSec)) * 1000;
        plan.visits = std::max(1, g_playVisits);
        g_gameTimeSec = plan.timeMs / 1000;
    } else {
        plan.budget = SideBudget::Visits;
        plan.visits = static_cast<int>(std::clamp<long>(amount, 1, 50000000));
        plan.timeMs = std::max(1, g_gameTimeSec) * 1000;
    }
    g_gameBudget = plan.budget;

    const bool red = SendMessageW(g_gameRedRadio, BM_GETCHECK, 0, 0) == BST_CHECKED;
    const bool fromHere = SendMessageW(g_gameFromHereCheck, BM_GETCHECK, 0, 0) == BST_CHECKED;
    if (fromHere && g_position.gameOver()) return;
    // 开始 without "from the position on screen" replaces the record.  Asking here
    // keeps the dialog open, so the answer can be "no, keep it" and the game is
    // simply not started -- rather than the dialog closing and a box appearing.
    if (!fromHere && !confirmDiscard()) return;

    // A model is trained for one rule set; playing it under another would fail on
    // the first search, so it is refused here, where the choice was made.
    if (plan.choice == EngineChoice::MctsNn) {
        const int modelIndex = modelIndexFor(plan.model);
        if (modelIndex >= 0) {
            const ModelEntry& entry = g_modelList[static_cast<std::size_t>(modelIndex)];
            if (!entry.onnx &&
                (entry.ruleset < 0 ||
                 !rulesetCompatible(static_cast<Ruleset>(entry.ruleset), g_ruleset))) {
                std::wstring text = L"这个模型是用“";
                text += modelRulesetHint(entry);
                text += L"规则”训练的，当前是“";
                text += rulesetLabel(g_ruleset);
                text += L"规则”。";
                MessageBoxW(g_hwnd, text.c_str(), L"模型与规则不匹配", MB_OK | MB_ICONINFORMATION);
                return;
            }
        }
    }
    const Player human = red ? Player::Red : Player::Black;
    const bool analysisMode = SendMessageW(g_gameAnalysisRadio, BM_GETCHECK, 0, 0) == BST_CHECKED;
    g_gameAnalysisMode = analysisMode;
    closeGameDialog();
    startGame(plan, human, fromHere, analysisMode);
}

LRESULT CALLBACK gameProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam) {
    switch (message) {
    case WM_ERASEBKGND: {
        RECT client{};
        GetClientRect(hwnd, &client);
        fillRectColor(reinterpret_cast<HDC>(wParam), client, kPanel);
        return 1;
    }
    // Labels would otherwise paint themselves in the system's button face: the
    // dialog's background is the window's own dark panel.
    case WM_CTLCOLORSTATIC: {
        HDC dc = reinterpret_cast<HDC>(wParam);
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, kText);
        return reinterpret_cast<LRESULT>(GetStockObject(NULL_BRUSH));
    }
    case WM_COMMAND:
        switch (LOWORD(wParam)) {
        case ID_GAME_START: acceptGameDialog(); return 0;
        case ID_GAME_CANCEL: closeGameDialog(); return 0;
        // "512" means 512 visits or 512 seconds depending on the unit, so picking a
        // unit puts that unit's own number back instead of re-reading the old one.
        case ID_GAME_UNIT: {
            if (HIWORD(wParam) != CBN_SELCHANGE) return 0;
            const bool byTime = SendMessageW(g_gameUnitBox, CB_GETCURSEL, 0, 0) == 1;
            wchar_t text[24]{};
            std::swprintf(text, 24, L"%d", byTime ? std::max(1, g_gameTimeSec)
                                                  : std::max(1, g_playVisits));
            SetWindowTextW(g_gameVisitsBox, text);
            SendMessageW(g_gameVisitsBox, EM_SETSEL, 0, -1);
            return 0;
        }
        // Two plain radio buttons are not a dialog's radio group: whichever one
        // was clicked, the pair is set here so exactly one is ever checked.
        case ID_GAME_HUMAN_RED:
        case ID_GAME_HUMAN_BLACK: {
            const bool red = LOWORD(wParam) == ID_GAME_HUMAN_RED;
            SendMessageW(g_gameRedRadio, BM_SETCHECK, red ? BST_CHECKED : BST_UNCHECKED, 0);
            SendMessageW(g_gameBlackRadio, BM_SETCHECK, red ? BST_UNCHECKED : BST_CHECKED, 0);
            return 0;
        }
        case ID_GAME_MODE_ANALYSIS:
        case ID_GAME_MODE_GENMOVE: {
            const bool analysis = LOWORD(wParam) == ID_GAME_MODE_ANALYSIS;
            SendMessageW(g_gameAnalysisRadio, BM_SETCHECK,
                         analysis ? BST_CHECKED : BST_UNCHECKED, 0);
            SendMessageW(g_gameGenmoveRadio, BM_SETCHECK,
                         analysis ? BST_UNCHECKED : BST_CHECKED, 0);
            return 0;
        }
        default: return 0;
        }
    case WM_CLOSE:
        closeGameDialog();
        return 0;
    case WM_KEYDOWN:
        if (wParam == VK_ESCAPE) {
            closeGameDialog();
            return 0;
        }
        if (wParam == VK_RETURN) {
            acceptGameDialog();
            return 0;
        }
        break;
    default:
        break;
    }
    return DefWindowProcW(hwnd, message, wParam, lParam);
}

void openGameDialog() {
    if (g_gameWnd) {
        SetForegroundWindow(g_gameWnd);
        return;
    }
    if (g_game.phase == GamePhase::Playing) {
        // A new game replaces the one being played: that one is finished first.
        endGame(GameEnd::Abandon);
    }
    RECT main{};
    GetWindowRect(g_hwnd, &main);
    // The layout below is in client coordinates, so the frame is added to the size
    // instead of taken out of it: the caption alone would otherwise push the
    // buttons past the bottom of the dialog.
    const int clientWidth = scale(470);
    const int clientHeight = scale(252);
    RECT frame{0, 0, clientWidth, clientHeight};
    AdjustWindowRectEx(&frame, WS_POPUP | WS_CAPTION | WS_SYSMENU, FALSE, WS_EX_DLGMODALFRAME);
    const int width = frame.right - frame.left;
    const int height = frame.bottom - frame.top;
    const int x = main.left + ((main.right - main.left) - width) / 2;
    const int y = main.top + ((main.bottom - main.top) - height) / 2;
    g_gameWnd = CreateWindowExW(WS_EX_DLGMODALFRAME, kGameClass, L"新建人机对局",
                                WS_POPUP | WS_CAPTION | WS_SYSMENU, x, y, width, height, g_hwnd,
                                nullptr, g_instance, nullptr);
    if (!g_gameWnd) return;

    const auto label = [&](const wchar_t* text, int left, int top, int boxWidth) {
        HWND item = CreateWindowExW(0, L"STATIC", text, WS_CHILD | WS_VISIBLE | SS_LEFT, left, top,
                                    boxWidth, scale(20), g_gameWnd, nullptr, g_instance, nullptr);
        SendMessageW(item, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
        return item;
    };

    label(L"引擎", scale(16), scale(22), scale(70));
    g_gameEngineBox = CreateWindowExW(0, L"COMBOBOX",
                                      L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP | WS_VSCROLL |
                                              CBS_DROPDOWNLIST,
                                      scale(96), scale(18), scale(346), scale(240), g_gameWnd,
                                      reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_GAME_ENGINE)),
                                      g_instance, nullptr);
    SendMessageW(g_gameEngineBox, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);

    g_gameEngineItems.clear();
    SendMessageW(g_gameEngineBox, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"MCTS（无网络）"));
    g_gameEngineItems.push_back(EngineMenuItem{EngineChoice::Mcts, std::string(), ProbMode::V4});
    const ProbMode probModes[] = {ProbMode::V0, ProbMode::V4, ProbMode::V4E, ProbMode::V5};
    for (ProbMode mode : probModes) {
        const std::wstring text = L"传统 · " + probModeLabel(mode);
        SendMessageW(g_gameEngineBox, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(text.c_str()));
        g_gameEngineItems.push_back(EngineMenuItem{EngineChoice::Prob, std::string(), mode});
    }
    int picked = 0;
    if (g_modelList.empty()) scanModels();
    for (const ModelEntry& entry : g_modelList) {
        const std::wstring text = L"网络 · " + entry.label + L"（" + modelRulesetHint(entry) + L"）";
        SendMessageW(g_gameEngineBox, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(text.c_str()));
        g_gameEngineItems.push_back(
            EngineMenuItem{EngineChoice::MctsNn, entry.enginePath, ProbMode::V4});
        if (g_engineChoice == EngineChoice::MctsNn && g_nnModelPath == entry.enginePath) {
            picked = static_cast<int>(g_gameEngineItems.size()) - 1;
        }
    }
    if (g_engineChoice == EngineChoice::Prob) {
        for (std::size_t i = 0; i < g_gameEngineItems.size(); ++i) {
            if (g_gameEngineItems[i].choice == EngineChoice::Prob &&
                g_gameEngineItems[i].probMode == g_probMode) {
                picked = static_cast<int>(i);
                break;
            }
        }
    }
    SendMessageW(g_gameEngineBox, CB_SETCURSEL, picked, 0);

    label(L"每步预算", scale(16), scale(62), scale(76));
    g_gameVisitsBox = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"",
                                      WS_CHILD | WS_VISIBLE | WS_TABSTOP | ES_NUMBER |
                                          ES_AUTOHSCROLL,
                                      scale(96), scale(58), scale(96), scale(24), g_gameWnd,
                                      reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_GAME_VISITS)),
                                      g_instance, nullptr);
    SendMessageW(g_gameVisitsBox, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
    // The number means whatever the box beside it says, so the unit is a choice and
    // not a word after the number.
    g_gameUnitBox = CreateWindowExW(0, L"COMBOBOX", L"",
                                    WS_CHILD | WS_VISIBLE | WS_TABSTOP | CBS_DROPDOWNLIST,
                                    scale(200), scale(56), scale(180), scale(120), g_gameWnd,
                                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_GAME_UNIT)),
                                    g_instance, nullptr);
    SendMessageW(g_gameUnitBox, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
    SendMessageW(g_gameUnitBox, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"搜索量：每步"));
    SendMessageW(g_gameUnitBox, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"时间：s/步"));
    SendMessageW(g_gameUnitBox, CB_SETCURSEL, g_gameBudget == SideBudget::TimeMs ? 1 : 0, 0);
    {
        wchar_t text[24]{};
        std::swprintf(text, 24, L"%d", g_gameBudget == SideBudget::TimeMs
                                          ? std::max(1, g_gameTimeSec)
                                          : std::max(1, g_playVisits));
        SetWindowTextW(g_gameVisitsBox, text);
        SendMessageW(g_gameVisitsBox, EM_SETSEL, 0, -1);
    }

    label(L"我执", scale(16), scale(102), scale(70));
    const auto radio = [&](const wchar_t* text, int left, int top, UINT id, bool checked) {
        HWND item = CreateWindowExW(0, L"BUTTON", text,
                                    WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_AUTORADIOBUTTON |
                                        WS_GROUP,
                                    left, top, scale(88), scale(22), g_gameWnd,
                                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), g_instance,
                                    nullptr);
        SendMessageW(item, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
        SendMessageW(item, BM_SETCHECK, checked ? BST_CHECKED : BST_UNCHECKED, 0);
        return item;
    };
    g_gameRedRadio = radio(L"红", scale(96), scale(100), ID_GAME_HUMAN_RED, true);
    g_gameBlackRadio = radio(L"黑", scale(172), scale(100), ID_GAME_HUMAN_BLACK, false);

    label(L"对局方式", scale(16), scale(140), scale(76));
    g_gameAnalysisRadio =
        radio(L"分析模式", scale(96), scale(138), ID_GAME_MODE_ANALYSIS, g_gameAnalysisMode);
    g_gameGenmoveRadio =
        radio(L"genmove", scale(196), scale(138), ID_GAME_MODE_GENMOVE, !g_gameAnalysisMode);

    g_gameFromHereCheck =
        CreateWindowExW(0, L"BUTTON", L"从当前局面开始",
                        WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_AUTOCHECKBOX, scale(16), scale(174),
                        scale(260), scale(22), g_gameWnd,
                        reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_GAME_FROM_HERE)), g_instance,
                        nullptr);
    SendMessageW(g_gameFromHereCheck, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
    if (g_position.gameOver()) EnableWindow(g_gameFromHereCheck, FALSE);

    const int buttonTop = scale(204);
    HWND start = CreateWindowExW(0, L"BUTTON", L"开始",
                                 WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_DEFPUSHBUTTON,
                                 scale(276), buttonTop, scale(80), scale(28), g_gameWnd,
                                 reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_GAME_START)),
                                 g_instance, nullptr);
    HWND cancel = CreateWindowExW(0, L"BUTTON", L"取消", WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                                  scale(366), buttonTop, scale(80), scale(28), g_gameWnd,
                                  reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_GAME_CANCEL)),
                                  g_instance, nullptr);
    for (HWND child : {start, cancel}) {
        SendMessageW(child, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
    }

    EnableWindow(g_hwnd, FALSE);
    ShowWindow(g_gameWnd, SW_SHOW);
    SetForegroundWindow(g_gameWnd);
    SetFocus(g_gameEngineBox);
}

// ---------------------------------------------------------------------------
// 新建 AI 对局
//
// Two machine players, each with its own engine process and its own budget, and a
// choice of how a move is produced: an analysis (so the numbers on screen are the
// ones the move came from) or a bare genmove (no analysis at all).  The game runs
// by itself from there -- this dialog is the only place anything is decided.
// ---------------------------------------------------------------------------
HWND g_aiGameWnd = nullptr;
HWND g_aiEngineBox[2] = {nullptr, nullptr};
HWND g_aiBudgetBox[2] = {nullptr, nullptr};
HWND g_aiUnitBox[2] = {nullptr, nullptr};
HWND g_aiAnalysisRadio = nullptr;
HWND g_aiGenmoveRadio = nullptr;
HWND g_aiFromHereCheck = nullptr;
// Parallel to each combo box's entries: entry 0 is plain MCTS, then one per model.
std::vector<EngineMenuItem> g_aiEngineItems[2];
// Remembered between openings: a second game usually wants the same two engines.
SidePlan g_aiPlan[2];
bool g_aiPlanValid = false;
bool g_aiAnalysisMode = true;

SidePlan defaultSidePlan() {
    SidePlan plan;
    plan.visits = std::max(1, g_playVisits);
    plan.timeMs = 1000;
    if (g_engineChoice == EngineChoice::Prob) {
        plan.choice = EngineChoice::Prob;
        plan.probMode = g_probMode;
        return plan;
    }
    std::string model = g_nnModelPath;
    if (model.empty() && !g_modelList.empty()) model = g_modelList.front().enginePath;
    if (!model.empty()) {
        plan.choice = EngineChoice::MctsNn;
        plan.model = model;
    } else {
        plan.choice = EngineChoice::Mcts;
    }
    return plan;
}

void closeAiGameDialog() {
    if (!g_aiGameWnd) return;
    EnableWindow(g_hwnd, TRUE);
    DestroyWindow(g_aiGameWnd);
    g_aiGameWnd = nullptr;
    for (int i = 0; i < 2; ++i) {
        g_aiEngineBox[i] = nullptr;
        g_aiBudgetBox[i] = nullptr;
        g_aiUnitBox[i] = nullptr;
        g_aiEngineItems[i].clear();
    }
    g_aiAnalysisRadio = nullptr;
    g_aiGenmoveRadio = nullptr;
    g_aiFromHereCheck = nullptr;
    SetForegroundWindow(g_hwnd);
    refresh();
}

// A model is trained for one rule set; a side that would fail on its first search
// is refused here, where the choice was made.
bool aiPlanRulesetOk(const SidePlan& plan) {
    if (plan.choice != EngineChoice::MctsNn) return true;
    const int index = modelIndexFor(plan.model);
    if (index < 0) return true;
    const ModelEntry& entry = g_modelList[static_cast<std::size_t>(index)];
    if (entry.onnx) return true;
    if (entry.ruleset >= 0 && rulesetCompatible(static_cast<Ruleset>(entry.ruleset), g_ruleset)) {
        return true;
    }
    std::wstring text = L"这个模型是用“";
    text += modelRulesetHint(entry);
    text += L"规则”训练的，当前是“";
    text += rulesetLabel(g_ruleset);
    text += L"规则”。";
    MessageBoxW(g_hwnd, text.c_str(), L"模型与规则不匹配", MB_OK | MB_ICONINFORMATION);
    return false;
}

void acceptAiGameDialog() {
    if (!g_aiGameWnd) return;
    SidePlan plans[2];
    for (int i = 0; i < 2; ++i) {
        int index = static_cast<int>(SendMessageW(g_aiEngineBox[i], CB_GETCURSEL, 0, 0));
        if (index < 0 || index >= static_cast<int>(g_aiEngineItems[i].size())) index = 0;
        const auto& item = g_aiEngineItems[i][static_cast<std::size_t>(index)];
        plans[i].choice = item.choice;
        plans[i].model = item.model;
        plans[i].probMode = item.probMode;
        wchar_t buffer[32]{};
        GetWindowTextW(g_aiBudgetBox[i], buffer, 32);
        wchar_t* end = nullptr;
        long value = std::wcstol(buffer, &end, 10);
        const int unit = static_cast<int>(SendMessageW(g_aiUnitBox[i], CB_GETCURSEL, 0, 0));
        if (end == buffer) {
            value = unit == 1 ? std::max(1, g_aiPlan[i].timeMs / 1000) : g_aiPlan[i].visits;
        }
        if (unit == 1) {
            plans[i].budget = SideBudget::TimeMs;
            plans[i].timeMs = static_cast<int>(std::clamp<long>(value, 1, kMaxTimeSec)) * 1000;
            plans[i].visits = std::max(1, g_aiPlan[i].visits);
        } else {
            plans[i].budget = SideBudget::Visits;
            plans[i].visits = static_cast<int>(std::clamp<long>(value, 1, 50000000));
            plans[i].timeMs = std::max(1000, g_aiPlan[i].timeMs);
        }
    }
    const bool analysisMode = SendMessageW(g_aiAnalysisRadio, BM_GETCHECK, 0, 0) == BST_CHECKED;
    const bool fromHere = SendMessageW(g_aiFromHereCheck, BM_GETCHECK, 0, 0) == BST_CHECKED;
    if (fromHere && g_position.gameOver()) return;
    if (!aiPlanRulesetOk(plans[0]) || !aiPlanRulesetOk(plans[1])) return;
    // 开始 without "from the position on screen" replaces the record; asking before
    // closing keeps the answer "no, keep it" from starting the game anyway.
    if (!fromHere && !confirmDiscard()) return;
    g_aiPlan[0] = plans[0];
    g_aiPlan[1] = plans[1];
    g_aiAnalysisMode = analysisMode;
    closeAiGameDialog();
    startAiGame(plans[0], plans[1], analysisMode, fromHere);
}

LRESULT CALLBACK aiGameProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam) {
    switch (message) {
    case WM_ERASEBKGND: {
        RECT client{};
        GetClientRect(hwnd, &client);
        fillRectColor(reinterpret_cast<HDC>(wParam), client, kPanel);
        return 1;
    }
    case WM_CTLCOLORSTATIC: {
        HDC dc = reinterpret_cast<HDC>(wParam);
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, kText);
        return reinterpret_cast<LRESULT>(GetStockObject(NULL_BRUSH));
    }
    case WM_COMMAND:
        switch (LOWORD(wParam)) {
        case ID_AI_START: acceptAiGameDialog(); return 0;
        case ID_AI_CANCEL: closeAiGameDialog(); return 0;
        // Same as the human dialog: the number in the box is in the unit it is read
        // with, so switching units brings that unit's own number back.
        case ID_AI_RED_UNIT:
        case ID_AI_BLACK_UNIT: {
            if (HIWORD(wParam) != CBN_SELCHANGE) return 0;
            const int side = LOWORD(wParam) == ID_AI_RED_UNIT ? 0 : 1;
            const bool byTime = SendMessageW(g_aiUnitBox[side], CB_GETCURSEL, 0, 0) == 1;
            wchar_t text[24]{};
            std::swprintf(text, 24, L"%d", byTime ? std::max(1, g_aiPlan[side].timeMs / 1000)
                                                  : std::max(1, g_aiPlan[side].visits));
            SetWindowTextW(g_aiBudgetBox[side], text);
            SendMessageW(g_aiBudgetBox[side], EM_SETSEL, 0, -1);
            return 0;
        }
        // Two plain radio buttons are not a dialog's radio group: whichever one
        // was clicked, the pair is set here so exactly one is ever checked.
        case ID_AI_MODE_ANALYSIS:
        case ID_AI_MODE_GENMOVE: {
            const bool analysis = LOWORD(wParam) == ID_AI_MODE_ANALYSIS;
            SendMessageW(g_aiAnalysisRadio, BM_SETCHECK,
                         analysis ? BST_CHECKED : BST_UNCHECKED, 0);
            SendMessageW(g_aiGenmoveRadio, BM_SETCHECK,
                         analysis ? BST_UNCHECKED : BST_CHECKED, 0);
            return 0;
        }
        default: return 0;
        }
    case WM_CLOSE:
        closeAiGameDialog();
        return 0;
    case WM_KEYDOWN:
        if (wParam == VK_ESCAPE) {
            closeAiGameDialog();
            return 0;
        }
        if (wParam == VK_RETURN) {
            acceptAiGameDialog();
            return 0;
        }
        break;
    default:
        break;
    }
    return DefWindowProcW(hwnd, message, wParam, lParam);
}

void fillAiEngineBox(int side, const SidePlan& plan) {
    HWND box = g_aiEngineBox[side];
    SendMessageW(box, CB_RESETCONTENT, 0, 0);
    g_aiEngineItems[side].clear();
    int picked = 0;
    SendMessageW(box, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"MCTS（无网络）"));
    g_aiEngineItems[side].push_back(
        EngineMenuItem{EngineChoice::Mcts, std::string(), ProbMode::V4});
    const ProbMode probModes[] = {ProbMode::V0, ProbMode::V4, ProbMode::V4E, ProbMode::V5};
    for (ProbMode mode : probModes) {
        const std::wstring text = L"传统 · " + probModeLabel(mode);
        SendMessageW(box, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(text.c_str()));
        g_aiEngineItems[side].push_back(EngineMenuItem{EngineChoice::Prob, std::string(), mode});
        if (plan.choice == EngineChoice::Prob && plan.probMode == mode) {
            picked = static_cast<int>(g_aiEngineItems[side].size()) - 1;
        }
    }
    if (g_modelList.empty()) scanModels();
    for (const ModelEntry& entry : g_modelList) {
        const std::wstring text = L"网络 · " + entry.label + L"（" + modelRulesetHint(entry) + L"）";
        SendMessageW(box, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(text.c_str()));
        g_aiEngineItems[side].push_back(
            EngineMenuItem{EngineChoice::MctsNn, entry.enginePath, ProbMode::V4});
        if (plan.choice == EngineChoice::MctsNn && plan.model == entry.enginePath) {
            picked = static_cast<int>(g_aiEngineItems[side].size()) - 1;
        }
    }
    SendMessageW(box, CB_SETCURSEL, picked, 0);
}

void openAiGameDialog() {
    if (g_aiGameWnd) {
        SetForegroundWindow(g_aiGameWnd);
        return;
    }
    if (g_game.phase == GamePhase::Playing) endGame(GameEnd::Abandon);
    if (!g_aiPlanValid) {
        g_aiPlan[0] = defaultSidePlan();
        g_aiPlan[1] = defaultSidePlan();
        g_aiPlanValid = true;
    }
    RECT main{};
    GetWindowRect(g_hwnd, &main);
    // The window is sized so the *client* is what the layout below assumes: a
    // caption's worth of extra height would otherwise push the buttons out of the
    // dialog, which is what happens when the two numbers are assumed equal.
    const int clientWidth = scale(600);
    const int clientHeight = scale(320);
    RECT frame{0, 0, clientWidth, clientHeight};
    AdjustWindowRectEx(&frame, WS_POPUP | WS_CAPTION | WS_SYSMENU, FALSE, WS_EX_DLGMODALFRAME);
    const int width = frame.right - frame.left;
    const int height = frame.bottom - frame.top;
    const int x = main.left + ((main.right - main.left) - width) / 2;
    const int y = main.top + ((main.bottom - main.top) - height) / 2;
    g_aiGameWnd = CreateWindowExW(WS_EX_DLGMODALFRAME, kAiGameClass, L"新建 AI 对局",
                                  WS_POPUP | WS_CAPTION | WS_SYSMENU, x, y, width, height, g_hwnd,
                                  nullptr, g_instance, nullptr);
    if (!g_aiGameWnd) return;

    const auto label = [&](const std::wstring& text, int left, int top, int boxWidth) {
        HWND item = CreateWindowExW(0, L"STATIC", text.c_str(), WS_CHILD | WS_VISIBLE | SS_LEFT,
                                    left, top, boxWidth, scale(20), g_aiGameWnd, nullptr,
                                    g_instance, nullptr);
        SendMessageW(item, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
        return item;
    };

    const wchar_t* sideNames[2] = {L"红方", L"黑方"};
    const int comboTop[2] = {scale(18), scale(94)};
    const int budgetTop[2] = {scale(54), scale(130)};
    for (int side = 0; side < 2; ++side) {
        label(sideNames[side], scale(16), comboTop[side] + scale(3), scale(70));
        g_aiEngineBox[side] = CreateWindowExW(
            0, L"COMBOBOX", L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP | WS_VSCROLL | CBS_DROPDOWNLIST,
            scale(96), comboTop[side], scale(470), scale(288), g_aiGameWnd,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(side == 0 ? ID_AI_RED_ENGINE
                                                                   : ID_AI_BLACK_ENGINE)),
            g_instance, nullptr);
        SendMessageW(g_aiEngineBox[side], WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);

        label(L"每步预算", scale(16), budgetTop[side] + scale(3), scale(76));
        g_aiBudgetBox[side] = CreateWindowExW(
            WS_EX_CLIENTEDGE, L"EDIT", L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP | ES_NUMBER |
                                               ES_AUTOHSCROLL,
            scale(96), budgetTop[side], scale(92), scale(24), g_aiGameWnd,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(side == 0 ? ID_AI_RED_BUDGET
                                                                   : ID_AI_BLACK_BUDGET)),
            g_instance, nullptr);
        SendMessageW(g_aiBudgetBox[side], WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);

        g_aiUnitBox[side] = CreateWindowExW(
            0, L"COMBOBOX", L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP | CBS_DROPDOWNLIST,
            scale(192), budgetTop[side] - scale(2), scale(160), scale(120), g_aiGameWnd,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(side == 0 ? ID_AI_RED_UNIT
                                                                   : ID_AI_BLACK_UNIT)),
            g_instance, nullptr);
        SendMessageW(g_aiUnitBox[side], WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
        SendMessageW(g_aiUnitBox[side], CB_ADDSTRING, 0,
                     reinterpret_cast<LPARAM>(L"搜索量：每步"));
        SendMessageW(g_aiUnitBox[side], CB_ADDSTRING, 0,
                     reinterpret_cast<LPARAM>(L"时间：s/步"));

        const SidePlan& plan = g_aiPlan[side];
        const bool byTime = plan.budget == SideBudget::TimeMs;
        SendMessageW(g_aiUnitBox[side], CB_SETCURSEL, byTime ? 1 : 0, 0);
        wchar_t text[24]{};
        std::swprintf(text, 24, L"%d", byTime ? std::max(1, plan.timeMs / 1000)
                                              : std::max(1, plan.visits));
        SetWindowTextW(g_aiBudgetBox[side], text);
        fillAiEngineBox(side, plan);
    }

    label(L"对局方式", scale(16), scale(172), scale(76));
    const auto radio = [&](const wchar_t* text, int top, UINT id, bool checked) {
        HWND item = CreateWindowExW(0, L"BUTTON", text,
                                    WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_AUTORADIOBUTTON | WS_GROUP,
                                    scale(96), top, scale(470), scale(22), g_aiGameWnd,
                                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), g_instance,
                                    nullptr);
        SendMessageW(item, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
        SendMessageW(item, BM_SETCHECK, checked ? BST_CHECKED : BST_UNCHECKED, 0);
        return item;
    };
    g_aiAnalysisRadio =
        radio(L"分析模式", scale(192), ID_AI_MODE_ANALYSIS, g_aiAnalysisMode);
    g_aiGenmoveRadio = radio(L"genmove", scale(216), ID_AI_MODE_GENMOVE, !g_aiAnalysisMode);

    g_aiFromHereCheck =
        CreateWindowExW(0, L"BUTTON", L"从当前局面开始",
                        WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_AUTOCHECKBOX, scale(16), scale(244),
                        scale(560), scale(22), g_aiGameWnd,
                        reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_AI_FROM_HERE)), g_instance,
                        nullptr);
    SendMessageW(g_aiFromHereCheck, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
    if (g_position.gameOver()) {
        EnableWindow(g_aiFromHereCheck, FALSE);
    }

    const int buttonTop = clientHeight - scale(46);
    HWND start = CreateWindowExW(0, L"BUTTON", L"开始",
                                 WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_DEFPUSHBUTTON,
                                 scale(404), buttonTop, scale(80), scale(28), g_aiGameWnd,
                                 reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_AI_START)),
                                 g_instance, nullptr);
    HWND cancel = CreateWindowExW(0, L"BUTTON", L"取消", WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                                  scale(492), buttonTop, scale(80), scale(28), g_aiGameWnd,
                                  reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_AI_CANCEL)),
                                  g_instance, nullptr);
    for (HWND child : {start, cancel}) {
        SendMessageW(child, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
    }

    EnableWindow(g_hwnd, FALSE);
    ShowWindow(g_aiGameWnd, SW_SHOW);
    SetForegroundWindow(g_aiGameWnd);
    SetFocus(g_aiEngineBox[0]);
}

// ---------------------------------------------------------------------------
// 自动分析: the dialog
// ---------------------------------------------------------------------------
HWND g_autoWnd = nullptr;
HWND g_autoFromBox = nullptr;
HWND g_autoToBox = nullptr;
HWND g_autoUnitBox = nullptr;
HWND g_autoValueBox = nullptr;
// Remembered between openings, one number per unit: "2000" visits is not two
// thousand seconds, and switching units must not read it that way.
int g_autoVisits = 0;   // 0 = the analysis budget
int g_autoSeconds = 1;
int g_autoTops = 50;
AutoBudget g_autoUnit = AutoBudget::Visits;

int autoMaxPly() {
    const std::vector<int> line = g_record.mainLine(g_record.root());
    return line.empty() ? 0 : g_record.depth(line.back());
}

int autoBudgetValue(AutoBudget budget) {
    switch (budget) {
    case AutoBudget::TimeMs: return std::max(1, g_autoSeconds);
    case AutoBudget::TopVisits: return std::max(1, g_autoTops);
    case AutoBudget::Visits: break;
    }
    return g_autoVisits > 0 ? g_autoVisits : std::max(1, g_analysisVisits);
}

AutoBudget autoBudgetAt(int index) {
    if (index == 1) return AutoBudget::TimeMs;
    if (index == 2) return AutoBudget::TopVisits;
    return AutoBudget::Visits;
}

void closeAutoDialog() {
    if (!g_autoWnd) return;
    EnableWindow(g_hwnd, TRUE);
    DestroyWindow(g_autoWnd);
    g_autoWnd = nullptr;
    g_autoFromBox = nullptr;
    g_autoToBox = nullptr;
    g_autoUnitBox = nullptr;
    g_autoValueBox = nullptr;
    SetForegroundWindow(g_hwnd);
    refresh();
}

void acceptAutoDialog() {
    if (!g_autoWnd) return;
    const auto readInt = [](HWND box, int fallback) {
        wchar_t buffer[32]{};
        GetWindowTextW(box, buffer, 32);
        wchar_t* end = nullptr;
        const long value = std::wcstol(buffer, &end, 10);
        if (end == buffer) return fallback;
        return static_cast<int>(std::clamp<long>(value, 0, 50000000));
    };
    const int last = autoMaxPly();
    int from = std::min(readInt(g_autoFromBox, 0), last);
    int to = std::min(readInt(g_autoToBox, last), last);
    if (to < from) std::swap(from, to);
    AutoBudget budget =
        autoBudgetAt(static_cast<int>(SendMessageW(g_autoUnitBox, CB_GETCURSEL, 0, 0)));
    if (searchDisplay() && budget == AutoBudget::TopVisits) budget = AutoBudget::Visits;
    int value = readInt(g_autoValueBox, autoBudgetValue(budget));
    value = budget == AutoBudget::TimeMs ? std::clamp(value, 1, kMaxTimeSec)
                                         : std::clamp(value, 1, 50000000);
    g_autoUnit = budget;
    switch (budget) {
    case AutoBudget::TimeMs: g_autoSeconds = value; break;
    case AutoBudget::TopVisits: g_autoTops = value; break;
    case AutoBudget::Visits: g_autoVisits = value; break;
    }
    closeAutoDialog();
    startAutoAnalysis(from, to, budget, value);
}

LRESULT CALLBACK autoProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam) {
    switch (message) {
    case WM_ERASEBKGND: {
        RECT client{};
        GetClientRect(hwnd, &client);
        fillRectColor(reinterpret_cast<HDC>(wParam), client, kPanel);
        return 1;
    }
    case WM_CTLCOLORSTATIC: {
        HDC dc = reinterpret_cast<HDC>(wParam);
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, kText);
        return reinterpret_cast<LRESULT>(GetStockObject(NULL_BRUSH));
    }
    case WM_COMMAND:
        switch (LOWORD(wParam)) {
        case ID_AUTO_START: acceptAutoDialog(); return 0;
        case ID_AUTO_CANCEL: closeAutoDialog(); return 0;
        // The number means whatever the unit says, so picking a unit brings that
        // unit's own number back instead of re-reading "2000" as half an hour.
        case ID_AUTO_UNIT: {
            if (HIWORD(wParam) != CBN_SELCHANGE) return 0;
            const AutoBudget budget = autoBudgetAt(
                static_cast<int>(SendMessageW(g_autoUnitBox, CB_GETCURSEL, 0, 0)));
            const std::wstring text = std::to_wstring(autoBudgetValue(budget));
            SetWindowTextW(g_autoValueBox, text.c_str());
            SendMessageW(g_autoValueBox, EM_SETSEL, 0, -1);
            return 0;
        }
        default: return 0;
        }
    case WM_CLOSE:
        closeAutoDialog();
        return 0;
    case WM_KEYDOWN:
        if (wParam == VK_ESCAPE) {
            closeAutoDialog();
            return 0;
        }
        if (wParam == VK_RETURN) {
            acceptAutoDialog();
            return 0;
        }
        break;
    default:
        break;
    }
    return DefWindowProcW(hwnd, message, wParam, lParam);
}

void openAutoAnalysisDialog() {
    if (g_autoWnd) {
        SetForegroundWindow(g_autoWnd);
        return;
    }
    if (g_game.phase == GamePhase::Playing) {
        MessageBoxW(g_hwnd, L"对局进行中：先 对局 → 结束对局，再自动分析。", L"自动分析",
                    MB_OK | MB_ICONINFORMATION);
        return;
    }
    RECT main{};
    GetWindowRect(g_hwnd, &main);
    const int clientWidth = scale(470);
    const int clientHeight = scale(152);
    RECT frame{0, 0, clientWidth, clientHeight};
    AdjustWindowRectEx(&frame, WS_POPUP | WS_CAPTION | WS_SYSMENU, FALSE, WS_EX_DLGMODALFRAME);
    const int width = frame.right - frame.left;
    const int height = frame.bottom - frame.top;
    const int x = main.left + ((main.right - main.left) - width) / 2;
    const int y = main.top + ((main.bottom - main.top) - height) / 2;
    g_autoWnd = CreateWindowExW(WS_EX_DLGMODALFRAME, kAutoClass, L"自动分析",
                                WS_POPUP | WS_CAPTION | WS_SYSMENU, x, y, width, height, g_hwnd,
                                nullptr, g_instance, nullptr);
    if (!g_autoWnd) return;

    const auto label = [&](const wchar_t* text, int left, int top, int boxWidth) {
        HWND item = CreateWindowExW(0, L"STATIC", text, WS_CHILD | WS_VISIBLE | SS_LEFT, left, top,
                                    boxWidth, scale(20), g_autoWnd, nullptr, g_instance, nullptr);
        SendMessageW(item, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
        return item;
    };
    const auto edit = [&](UINT id, int left, int top, int boxWidth, int value) {
        HWND item = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"",
                                    WS_CHILD | WS_VISIBLE | WS_TABSTOP | ES_NUMBER | ES_AUTOHSCROLL,
                                    left, top, boxWidth, scale(24), g_autoWnd,
                                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), g_instance,
                                    nullptr);
        SendMessageW(item, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
        const std::wstring text = std::to_wstring(value);
        SetWindowTextW(item, text.c_str());
        SendMessageW(item, EM_SETSEL, 0, -1);
        return item;
    };

    label(L"起始手", scale(16), scale(21), scale(48));
    g_autoFromBox = edit(ID_AUTO_FROM, scale(68), scale(18), scale(60), 0);
    label(L"结束手", scale(150), scale(21), scale(48));
    g_autoToBox = edit(ID_AUTO_TO, scale(202), scale(18), scale(60), autoMaxPly());

    label(L"预算", scale(16), scale(61), scale(40));
    g_autoUnitBox = CreateWindowExW(0, L"COMBOBOX", L"",
                                    WS_CHILD | WS_VISIBLE | WS_TABSTOP | CBS_DROPDOWNLIST,
                                    scale(68), scale(59), scale(250), scale(160), g_autoWnd,
                                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_AUTO_UNIT)),
                                    g_instance, nullptr);
    SendMessageW(g_autoUnitBox, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
    SendMessageW(g_autoUnitBox, CB_ADDSTRING, 0,
                 reinterpret_cast<LPARAM>(L"分析量：每点"));
    SendMessageW(g_autoUnitBox, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"时间：s/点"));
    // A traditional search has no per-move visit shares, so "until the first
    // candidate has N" has nothing to measure.  The option is absent, not a
    // disabled row that would suggest the engine could answer it.
    const bool topVisits = !searchDisplay();
    if (topVisits) {
        SendMessageW(g_autoUnitBox, CB_ADDSTRING, 0,
                     reinterpret_cast<LPARAM>(L"一选分析量：每点"));
    }
    if (!topVisits && g_autoUnit == AutoBudget::TopVisits) g_autoUnit = AutoBudget::Visits;
    SendMessageW(g_autoUnitBox, CB_SETCURSEL,
                 g_autoUnit == AutoBudget::TimeMs ? 1 : (g_autoUnit == AutoBudget::TopVisits ? 2 : 0),
                 0);
    g_autoValueBox = edit(ID_AUTO_VALUE, scale(326), scale(58), scale(120),
                          autoBudgetValue(g_autoUnit));

    const int buttonTop = clientHeight - scale(46);
    HWND start = CreateWindowExW(0, L"BUTTON", L"开始",
                                 WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_DEFPUSHBUTTON,
                                 scale(276), buttonTop, scale(80), scale(28), g_autoWnd,
                                 reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_AUTO_START)),
                                 g_instance, nullptr);
    HWND cancel = CreateWindowExW(0, L"BUTTON", L"取消", WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                                  scale(366), buttonTop, scale(80), scale(28), g_autoWnd,
                                  reinterpret_cast<HMENU>(static_cast<INT_PTR>(ID_AUTO_CANCEL)),
                                  g_instance, nullptr);
    for (HWND child : {start, cancel}) {
        SendMessageW(child, WM_SETFONT, reinterpret_cast<WPARAM>(g_fontUi), TRUE);
    }

    EnableWindow(g_hwnd, FALSE);
    ShowWindow(g_autoWnd, SW_SHOW);
    SetForegroundWindow(g_autoWnd);
    SetFocus(g_autoFromBox);
}

// `,`: play the move the numbers point at, without hunting for its mark.  Study
// only -- against the engine its advice is not drawn and an AI game is not the
// user's move -- and silent when there is no analysis to follow.
void playAnalysisChoice() {
    if (g_game.phase == GamePhase::Playing) return;
    if (g_thinking || !humanToMove() || g_position.gameOver()) return;
    Move move = analysisChoice();
    if (!move.valid() && g_position.mustPass()) move = Move(kPassCell, kPassNumber);
    if (!move.valid()) return;
    recordMove(move, g_position.sideToMove());
}

void handleBoardClick(int cell) {
    if (g_thinking || !humanToMove() || g_position.gameOver()) return;
    if (g_position.stoneAt(cell) != 0) {
        MessageBeep(MB_OK);
        return;
    }
    if (g_position.remaining(g_position.sideToMove(), g_selected) <= 0) {
        g_selected = firstAvailable(g_position.sideToMove());
    }
    const Move move(cell, g_selected);
    const Player mover = g_position.sideToMove();
    if (!g_position.isLegal(move)) {
        MessageBeep(MB_ICONWARNING);
        return;
    }
    recordMove(move, mover);
    if (aiToMove()) maybeAiMove();
}

void handleClick(POINT point) {
    Layout layout = computeLayout(g_hwnd);
    Chrome chrome = computeChrome(layout);

    if (contains(chrome.aMinus, point)) {
        setAValue(g_aValue - kAValueStep);
        return;
    }
    if (contains(chrome.aPlus, point)) {
        setAValue(g_aValue + kAValueStep);
        return;
    }
    // The pieces in hand: clicking one selects that number.  It is the primary
    // way to pick one, so it stays on the board's controls, not in a panel.
    for (int side = 0; side < 2; ++side) {
        if (side != static_cast<int>(g_position.sideToMove())) continue;
        for (int n = 0; n < 9; ++n) {
            if (contains(chrome.chips[side][n], point)) {
                selectNumber(n + 1);
                return;
            }
        }
    }
    // The chart: a click on a point jumps to that move.  It is the only place the
    // whole game can be reached in one click.
    if (!searchDisplay() && layout.analysisPanel && contains(layout.left, point)) {
        int target = -1;
        if (chartNodeAt(point, &target)) goToNode(target);
        return;
    }
    // The tree: click a node to go back (or forward) to it.
    if (contains(layout.right, point)) {
        const TreeLayout tree = computeTreeLayout(layout, g_treeScroll);
        for (const TreeCell& cell : tree.cells) {
            if (contains(cell.box, point)) {
                goToNode(cell.node);
                return;
            }
        }
        return;
    }
    if (contains(layout.board, point)) {
        const int x = (point.x - layout.board.left) / layout.cell;
        const int row = (point.y - layout.board.top) / layout.cell;
        if (x >= 0 && x < 9 && row >= 0 && row < 9) handleBoardClick(index(x, 8 - row));
    }
}

void updateHover(POINT point) {
    Layout layout = computeLayout(g_hwnd);
    int next = -1;
    if (contains(layout.board, point)) {
        const int x = (point.x - layout.board.left) / layout.cell;
        const int row = (point.y - layout.board.top) / layout.cell;
        if (x >= 0 && x < 9 && row >= 0 && row < 9) next = index(x, 8 - row);
    }
    if (next != g_hoverCell) {
        g_hoverCell = next;
        refresh();
    }
}

// One ply back (-1) or one ply along the trunk (+1): what ↑/↓ and the wheel do.
void stepRecord(int direction) {
    const int current = g_record.current();
    int target = -1;
    if (direction < 0) {
        target = g_record.parentOf(current);
    } else {
        const auto& children = g_record.childrenOf(current);
        if (!children.empty()) target = children.front();
    }
    if (target < 0) return;
    goToNode(target);
    g_treeScroll = treeScrollFor(g_record.current());
}

// ---------------------------------------------------------------------------
// Record files
// ---------------------------------------------------------------------------
// The record is the work: a menu item sits next to 保存棋谱 only pixels away, so
// anything that throws the record away asks first.  An empty record and one that
// matches its file ask nothing -- there is nothing to lose.
bool confirmDiscard() {
    if (!g_recordDirty || g_record.count() <= 1) return true;
    return MessageBoxW(g_hwnd, L"这会清空当前棋谱和它的分析，是否继续？", L"清空棋谱",
                       MB_YESNO | MB_ICONQUESTION | MB_DEFBUTTON2) == IDYES;
}

// Closing the window: the record on screen is not on disk, so it gets one chance.
// 是 = 保存（保存对话框被取消就当作不退出）, 否 = 直接退出, 取消 = 不退出.
bool confirmClose() {
    if (!g_recordDirty || g_record.count() <= 1) return true;
    const int answer = MessageBoxW(g_hwnd, L"棋谱还没有保存。要先保存吗？", L"退出数弈",
                                   MB_YESNOCANCEL | MB_ICONQUESTION | MB_DEFBUTTON1);
    if (answer == IDCANCEL) return false;
    if (answer == IDNO) return true;
    return saveRecordToFile();
}

bool saveRecordToFile() {
    wchar_t file[MAX_PATH] = L"shuyi-record.syp";
    std::wstring filter;
    filter += L"数弈棋谱 (*.syp)";
    filter.push_back(0);
    filter += L"*.syp";
    filter.push_back(0);
    filter += L"所有文件 (*.*)";
    filter.push_back(0);
    filter += L"*.*";
    filter.push_back(0);
    filter.push_back(0);
    OPENFILENAMEW dialog{};
    dialog.lStructSize = sizeof(dialog);
    dialog.hwndOwner = g_hwnd;
    dialog.lpstrFilter = filter.c_str();
    dialog.lpstrFile = file;
    dialog.nMaxFile = MAX_PATH;
    dialog.lpstrDefExt = L"syp";
    dialog.lpstrTitle = L"保存棋谱";
    dialog.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetSaveFileNameW(&dialog)) return false;

    const std::string text = g_record.save(g_ruleset);
    std::wstring error;
    if (!writeTextFile(file, text, &error)) {
        MessageBoxW(g_hwnd, (L"棋谱没有保存。\n" + error).c_str(), L"保存棋谱",
                    MB_OK | MB_ICONERROR);
        return false;
    }
    g_recordDirty = false;
    g_engineMessage = L"棋谱已保存";
    refresh();
    return true;
}

// Reads a record file into the window.  Shared by the dialog and `--open`, so a
// .syp file can be opened by double-clicking it.
bool loadRecordFromPath(const std::wstring& path) {
    std::FILE* handle = shuyi::fopenUtf8(narrowUtf8(path), "rb");
    if (!handle) {
        MessageBoxW(g_hwnd, (L"无法打开这个文件： " + path).c_str(), L"载入棋谱",
                    MB_OK | MB_ICONERROR);
        return false;
    }
    std::string text;
    char buffer[4096];
    for (std::size_t got = std::fread(buffer, 1, sizeof(buffer), handle); got > 0;
         got = std::fread(buffer, 1, sizeof(buffer), handle)) {
        text.append(buffer, got);
    }
    std::fclose(handle);
    return loadRecordFromText(text);
}

bool loadRecordFromFile() {
    // A game in progress is put away first: its own save dialog would be the thing
    // that asked, and the record below is what the user is about to replace.
    endGame(GameEnd::Abandon);
    if (!confirmDiscard()) return false;
    wchar_t file[MAX_PATH] = L"";
    std::wstring filter;
    filter += L"数弈棋谱 (*.syp)";
    filter.push_back(0);
    filter += L"*.syp";
    filter.push_back(0);
    filter += L"所有文件 (*.*)";
    filter.push_back(0);
    filter += L"*.*";
    filter.push_back(0);
    filter.push_back(0);
    OPENFILENAMEW dialog{};
    dialog.lStructSize = sizeof(dialog);
    dialog.hwndOwner = g_hwnd;
    dialog.lpstrFilter = filter.c_str();
    dialog.lpstrFile = file;
    dialog.nMaxFile = MAX_PATH;
    dialog.lpstrDefExt = L"syp";
    dialog.lpstrTitle = L"载入棋谱";
    dialog.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetOpenFileNameW(&dialog)) return false;

    return loadRecordFromPath(file);
}

bool loadRecordFromText(const std::string& text) {
    // A record on disk is not the game in progress: that one is finished (and
    // saved) first, whatever the user was doing with it.  An automatic run is
    // walking the record that is about to be replaced.
    stopAutoAnalysis();
    endGame(GameEnd::Abandon);
    const Ruleset previousRuleset = g_ruleset;
    GameRecord loaded;
    Ruleset ruleset = g_ruleset;
    std::string error;
    if (!loaded.load(text, &ruleset, &error)) {
        MessageBoxW(g_hwnd, (L"这个文件不是数弈棋谱：\n" + widen(error)).c_str(), L"载入棋谱",
                    MB_OK | MB_ICONERROR);
        return false;
    }
    g_record = std::move(loaded);
    g_ruleset = ruleset;
    g_game = GameSession();
    clearAnalysisState();
    g_engineMessage = L"棋谱已载入";
    rebuildPosition();
    // recordResultIfOver() writes the exact value of a finished position, which is
    // part of what the file says; both happen here, so the record stays clean.
    recordResultIfOver();
    g_recordDirty = false;
    syncRulesetChecks();
    syncGameMenu();
    saveSettings();
    if (g_engineChoice != EngineChoice::Off && g_engineReady) {
        // The engine takes the rule set at start-up, so only a record with another
        // rule set needs a restart; otherwise replaying the line is enough.  The
        // restart is also the fragile path (a probe racing the process it just
        // killed), so it is worth not taking it when nothing changed.
        if (ruleset != previousRuleset) startEngineProcess();
        else syncEnginePosition();
    }
    g_treeScroll = std::max(0, treeScrollFor(g_record.current()));
    refresh(true);
    return true;
}

// ---------------------------------------------------------------------------
// Help
// ---------------------------------------------------------------------------
void openProjectPage() {
    ShellExecuteW(g_hwnd, L"open", kProjectUrl, nullptr, nullptr, SW_SHOWNORMAL);
}

void showGuide() {
    std::wstring text;
    text += L"数弈 · 规则\n\n";
    text += L"1. 9×9 棋盘，横坐标 a–i，纵坐标 1–9。\n";
    text += L"2. 红黑双方，红先，轮流在空格落子；棋子落下后不可移动、不可移除。\n";
    text += L"3. 每方有数字 1–9 各三枚，共 27 枚。同数字棋子彼此完全相同。\n";
    text += L"4. 双方 54 枚棋子全部落完后终局。\n\n";
    text += L"计分：单格分 = sgn(附近红子最大数字 − 附近黑子最大数字)，"
            L"“附近”指曼哈顿距离 ≤1 的格子（含该格自身）。\n";
    text += L"局面分 = 81 个格子分之和 + A值。局面分 >0 红胜，<0 黑胜，=0 平局。\n\n";
    text += L"传统引擎（V0 / V4 / V4-E / V5）\n\n";
    text += L"· 引擎 → 传统引擎 的四个模式共用同一个程序 shuyi_prob_engine.exe：\n";
    text += L"  V0 = P + 0.55H + A；V4 = V0 + 6J；V4-E = V4 的 J 项只在开局保留，"
            L"按 1 - clamp((手数-14)/8, 0, 1) 递减。J 是严格高低数字阵型的协同分。\n";
    text += L"  V5 保留 V4 的 H/J/A 项并重新标定 H、J、q 的权重，P 与高数结构加入：不放回抽样、"
            L"锁定格、中心/拥挤折扣、内缩四角先验、跨格相关性、边路大子浪费惩罚和控制格重合"
            L"惩罚；默认模式为 V5。\n";
    text += L"· 这是一个深度优先的 alpha-beta 搜索，不是 MCTS。它只发布：最优点、主变、"
            L"搜索量（节点）、搜索层数、分值、用时；没有胜率、没有目差、没有每个点的价值，"
            L"也没有候选列表。左侧面板因此只画这几项；棋盘只标最优点，棋谱行不画评估色块。"
            L"面板底部仍有分值横条和走势图：横条把分值 [-5,5] 映射到红黑比例，走势图画的是"
            L"每一手的分值，不是胜率。\n";
    text += L"· 最优点是一个和棋子同形状、同大小的圆角方框，内部蓝色、边框是下一手的颜色；"
            L"框里的数字是下一手要落的数字。鼠标停在最优点上，棋盘会按主变从第 1 手开始"
            L"依次画出后续，右上角的黄色数字是步序（第 1 手也有）。\n";
    text += L"· 分析 → ownership 里，传统引擎可以 不显示 或 显示当前 ownership（当前局面自己"
            L"算出的归属）；预测 ownership 需要网络的逐格地图，传统引擎没有，所以这一项是灰的。\n";
    text += L"· 这里的“搜索量”是节点数：分析量填 512 就是这次搜索最多约 512 个节点；"
            L"时间预算到点由窗口发 stop。它不保存搜索树（capabilities 里的 stateless=1），"
            L"所以自动分析不能靠“继续同一棵树”来扩展一个点，每个点都是一次独立搜索。\n";
    text += L"· 分值从行棋方看，已经包含 A值；A值仍然可用，改 A值会重建搜索。\n";
    text += L"· 引擎菜单里的 V0 / V4 / V4-E / V5 是单选，选中即启动或重启传统引擎；"
            L"选 MCTS 会切回原来的 MCTS 引擎。传统引擎不会替换 MCTS，MCTS 也不会被它替换。\n";
    text += L"· 新建人机对局和新建 AI 对局里，传统引擎的四种模式各是一行；"
            L"对局方式、每步预算、执红执黑都与 MCTS 相同。\n\n";
    text += L"操作\n\n";
    text += L"· 数字键 1–9：选择落子的数字（也可以点下方棋子）。\n";
    text += L"· 点击棋盘：落子。没有对局时两边都由你落，电脑不会自己走。\n";
    text += L"· 对局 → 新建人机对局：选引擎、每步预算（时间 s/步 或 搜索量/步）、你执红还是执黑、"
            L"对局方式（分析模式 / genmove）、是否从当前局面开始。分析模式下机器的每一手先跑一次"
            L"搜索，数字进棋谱；genmove 只要着法，那个局面的棋谱里就没有数字。对局中只有轮到你时"
            L"才能落子；左侧面板不画，但当前分值（局面分 + A值）画在底部栏。\n";
    text += L"· 对局 → 新建 AI 对局：两台引擎自己下完整盘棋，不用你动手。红黑两侧各选引擎和模型、"
            L"各自的每步预算（时间 s/步 或 搜索量/步），再选分析模式或 genmove。"
            L"两个引擎始终在两个独立进程里。对局中面板、标记和棋谱色块都照常显示，"
            L"鼠标停在标记上照样能看那一手之后的主变；传统引擎仍然是只显示搜索字段的面板。\n";
    text += L"· 分析 → 自动分析：给一个手数范围和预算（分析量/点——MCTS 是访问数，传统引擎是节点数；"
            L"时间 s/点；一选分析量/点——算到第一推荐拿到这么多为止），窗口从起始手一路算到结束手。"
            L"MCTS 每一步都接着上一步的搜索树；传统引擎不保存树，每个点是一次独立搜索。"
            L"改变局面的操作会停下它（落子、翻棋谱、换引擎或规则、新开一局、调 A值）；滚动棋谱"
            L"列表、打开菜单或对话框不会。\n";
    text += L"· 对局 → 认输 / 结束对局：认输判你负（AI 对局里没有认输），结束对局按当前局面判胜负。"
            L"对局结束会弹窗，并把带分析的棋谱存进程序旁边的 对局 文件夹"
            L"（文件名是开始时间 + 你执哪方 + 结果；AI 对局写 AI对局）。\n";
    text += L"· 底部栏右侧是这一局的双方：红块 vs 黑块，块里写这一侧的引擎或模型名，轮到哪一方走，"
            L"那一块就有金色边。人机对局里你那一侧写「你」。这条信息随棋谱保存，所以重开一份旧棋谱"
            L"也还看得见；没有记录的棋谱不画。\n";
    text += L"· 空格：开始 / 暂停分析；分析到上限后再按一次会继续，不再限量。开着分析落子，"
            L"会在新局面自动接着算（到过上限也一样）。对局中空格不做事。\n";
    text += L"· 逗号（,）：直接落「分析的最优点」，不用去找那个标记；没有分析就什么也不做。"
            L"只在不带对局的时候有用——人机对局和 AI 对局里都忽略，那里数字是建议、或者轮不到你走。\n";
    text += L"· ↑ / ↓ 或鼠标滚轮：在棋谱里上一步 / 下一步（↓ 走主干；滚轮在棋谱面板上是滚动那一列，"
            L"在别处都是前后翻一手）。开着分析时，翻到哪个局面就在哪个局面接着算，不用再按空格；"
            L"分析停着时落子或后翻一手，新局面的数字立刻显示（引擎的树跟着落子走了过去），"
            L"再按空格就从这份数字继续。对局中不能翻棋谱。\n";
    text += L"· Delete：删除当前着法及其后续，连同它们的分析。\n";
    text += L"· Ctrl+S：保存棋谱（等同 文件 → 保存棋谱…）；Ctrl+N：新建人机对局。\n";
    text += L"· 会清空棋谱的操作都会先问一句（默认停在“否”）：新棋谱、载入棋谱、以及不勾“从当前局面"
            L"开始”的新对局。关窗口时棋谱没存会问要不要保存（是 = 存完再退，取消 = 不退）。\n";
    text += L"· 左侧面板是分析的产物，右侧是棋谱：每一着一行，换个走法会在那一手下面缩进出一段变着"
            L"（行首的 ⌞ 紧贴这一行的手数，上端停在分叉那一行的下面），实际走的下一手排在变着之后；"
            L"回到旧行时原来的分析还在。人机对局中左侧不显示，局面上的分析标记也不画——"
            L"那些数字就是建议；两台引擎对下时没人可建议，面板和标记照常显示。"
            L"传统引擎按上一节只显示最优点、主变、搜索量、层数和分值，不显示下面这些 MCTS 字段。\n";
    text += L"· 人机对局中棋谱每行的评估色块也不显示；对局一结束，面板、标记和色块一起回来，"
            L"整盘的分析都在：AI 每一步的搜索就是那个局面的分析，落子后又顺着同一棵搜索树"
            L"接着算你在想的这个局面，所以两边都不白算。\n";
    text += L"· 左侧走势折线画整盘棋（传统引擎不画）：实线走主干（每处分叉优先左侧），只在当前点的分叉处另画一支"
            L"虚线变着；青色是胜率、金色是目差，目差在右边有刻度。当前这一步用一条浅灰竖线标出，"
            L"点图上任何一个点就跳到那一步。\n";
    text += L"· 终局时棋盘上不盖任何东西：左侧第一行是灰色的“终局”，下面写“谁胜”和最终分值，"
            L"胜率横条整条是赢家的颜色。\n";
    text += L"· 棋盘上每个分析标记（传统引擎只画最优点）：胜率 / 访问数 / 预期终局分；右上角的小圆是要落的那颗子的数字"
            L"（同一个格子能下九个数字），圆的底色是行棋方的颜色。所有有访问的格子都显示，不再只保留前六名；"
            L"零访问但已证明的格子也显示。一个格子只有部分数字被证明时，右下角用一个小金色方块标出（不写数量），并照常显示访问数；"
            L"所有合法数字都证明后，中排的访问数不再显示。\n";
    text += L"· 标记底色以全局一选（选点列表第一行）为基准：一选是亮蓝，其余按各自胜率与一选胜率之差走绿→红"
            L"（持平为绿，低 10 个百分点为红）；不是和场上最高胜率比。\n";
    text += L"· 鼠标停在某个分析标记上，那些数字暂时收起来，棋盘改画引擎预期的主变：悬停那一手在最下面"
            L"（最深），后面每一手逐渐变淡，每一手右上角的明黄色小圆写着它是第几步。移开就回来。"
            L"只有棋盘上画出来的标记能这样预览；传统引擎没有逐点标记，主变以文字显示。"
            L"按住 Ctrl 悬停任意一格，会在鼠标附近列出这一格的数字（规则不允许的格子写「坐标 无合法走法」）："
            L"表头一行写坐标和「完全精确求解 / 胜负全部已证明 · 目差未全解 / 不完全精确求解 / 没有精确求解」；"
            L"「完全精确求解」要求每个数字的胜负和精确目差都已解出，只有胜负全证时写「胜负全部已证明 · 目差未全解」，"
            L"没有数据时只写「坐标 无分析」；已证明的数字不显示访问数（该栏写「--」）；"
            L"行按引擎给的访问数、胜率、目差依次排序（已证明的数字仍按它的访问数参与排序）；"
            L"左侧色块沿用棋盘标记的配色：全局一选（选点列表第一行）那一手亮蓝，"
            L"其余按与一选胜率的差红→绿（持平为绿，低 10 个百分点为红），不是按本格内的次序上色；"
            L"没有数据的数字不列。表直接读窗口缓存的当前分析（每次 info 的 cells 都带整格的数字清单），"
            L"悬停不再向引擎提问，也不会出现「正在读取」。普通悬停的主变含义不变。\n";
    text += L"· 最后一步是深色圆角圈、外面一圈浅色，红子黑子都看得清；分析模式下棋盘还会用同色同形的"
            L"轮廓线标出棋谱接下来走的那一手（粗线），这一局面其他的变着用细线。\n";
    text += L"· 走势图钉在面板底部，最宽和面板一样、最高不超过宽，是一块方的或扁的图；上面有几行内容"
            L"都不会让它变形。窗口放大时两侧面板跟着变宽。\n";
    text += L"· 棋谱每行左边的小色块是这一手的变化：落这一手之后的胜率减去落之前的胜率（都从走这一手"
            L"的一方看）。涨 5 个百分点以上是蓝、差不多是绿；掉 20 个百分点是红、掉 40 个是紫，中间"
            L"过渡。目差是另一把尺子：掉 5 分是红、10 分是紫；两把尺子取更差的那个，胜率没动而分值"
            L"掉了 5 分照样是红。\n";
    text += L"· 分析 → ownership 有三项（传统引擎下这三项不可用）。当前：这一步盘面自己算出来的归属（每格按它和上下左右四格"
            L"里红黑各自的最大数字定），不用引擎，81 格之和就是盘面的原始分差（A值之前）。预测："
            L"引擎算出的终局归属，需要 gen_022 之后带三分类头的模型，打开时向引擎要一次这个局面的"
            L"归属。它是搜索结果：每个搜到的节点都留一张图，发布的是按每条边访问次数加权平均下来的"
            L"一张，所以分析过程中它会跟着访问数变，偏重访问最多的那些路。颜色按归属分：当前是红=红方、"
            L"黑=黑方，预测从行棋方看（正数算行棋方那一色），深浅是把握，当前是确定的、同一种深浅。"
            L"局面已经求解出来（最后几手被算完）时，预测不是网络估的，而是最优着法一路走到底的等概率"
            L"平均——同样最优的点可能不止一个，终局棋盘也就不止一张。\n";
    text += L"· 鼠标停在棋盘上的分析标记上（有数字的那些点）时，预测换成「落这一手之后」的归属："
            L"窗口把指针在哪一手告诉引擎，图跟着分析一起回来；每个格子的图都留在窗口的缓存里，"
            L"指回见过的格子立即用它，新到的分析再把它更新。搜索过程中就是下一条分析，引擎空闲时会"
            L"后台要一次快照来更新缓存（不挡画面，界面不等它）。引擎那边求解得动就交给求解器，"
            L"搜索里有这个子节点就直接读它，都没有才问网络。"
            L"同时照旧画出那一手往后的主变：网络局面读的是搜索树里的线，求解局面由解自己走出一条"
            L"最优线（先下这一手——哪怕它是坏棋——之后双方都走最优），一直走到终局。\n";
    text += L"· 三项的选中状态存在 shuyi-ui.ini 里；模型没有这个头时选“预测”会提示。\n";
    text += L"· 分析会一起存进棋谱；载入棋谱时，每个局面的分析跟着回来。\n";
    text += L"· 下方每一步棋子右上角的小数字是这种数字还剩几颗（9³ = 还有三颗 9）。\n";
    text += L"· 左下角 A值 可以按 ± 调整（也可在 引擎 → 设置 里改）。\n";
    text += L"· 文件 菜单里是新棋谱（清空）、保存棋谱、载入棋谱。\n\n";
    text += L"项目主页（规则、引擎、模型的发布都在这里）：\n";
    text += kProjectUrl;
    MessageBoxW(g_hwnd, text.c_str(), L"使用指南", MB_OK | MB_ICONINFORMATION);
}

void showAbout() {
    std::wstring text;
    text += L"数弈\n\n";
    text += L"一个 9×9 的数字落子棋。原生 Win32/GDI 界面，非 Web 实现。\n";
    text += L"界面只负责规则、局面和显示；搜索与计算全部在这个窗口之外的引擎进程里，"
            L"两者只通过行协议对话。\n\n";
    text += L"引擎模型与源码的发布：\n";
    text += kProjectUrl;
    MessageBoxW(g_hwnd, text.c_str(), L"关于数弈", MB_OK | MB_ICONINFORMATION);
}

// ---------------------------------------------------------------------------
// Fonts / menus / window
// ---------------------------------------------------------------------------
HFONT makeFont(int points, bool bold, const wchar_t* face = L"Microsoft YaHei UI") {
    LOGFONTW lf{};
    lf.lfHeight = -MulDiv(points, g_dpi, 72);
    lf.lfWeight = bold ? FW_BOLD : FW_NORMAL;
    lf.lfCharSet = DEFAULT_CHARSET;
    lf.lfQuality = ANTIALIASED_QUALITY;
    lstrcpynW(lf.lfFaceName, face, LF_FACESIZE);
    return CreateFontIndirectW(&lf);
}

void createFonts() {
    g_fontTitle = makeFont(24, true);
    g_fontSubtitle = makeFont(10, false);
    g_fontTurn = makeFont(15, true);
    g_fontBig = makeFont(17, true);
    g_fontPiece = makeFont(19, true);
    g_fontUi = makeFont(12, false);
    g_fontSmall = makeFont(10, false);
    g_fontCoord = makeFont(10, false);
    g_fontTiny = makeFont(8, false);
}

void destroyFonts() {
    for (HFONT* font : {&g_fontTitle, &g_fontSubtitle, &g_fontTurn, &g_fontBig, &g_fontPiece,
                        &g_fontUi, &g_fontSmall, &g_fontCoord, &g_fontTiny}) {
        if (*font) DeleteObject(*font);
        *font = nullptr;
    }
}

void createMenuBar(HWND hwnd) {
    HMENU menu = CreateMenu();
    HMENU file = CreatePopupMenu();
    HMENU game = CreatePopupMenu();
    HMENU engine = CreatePopupMenu();
    HMENU rulesetMenu = CreatePopupMenu();
    HMENU analyse = CreatePopupMenu();
    HMENU help = CreatePopupMenu();
    HMENU model = CreatePopupMenu();
    HMENU prob = CreatePopupMenu();

    AppendMenuW(file, MF_STRING, ID_NEW_GAME, L"新棋谱（清空）");
    AppendMenuW(file, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(file, MF_STRING, ID_SAVE_RECORD, L"保存棋谱…\tCtrl+S");
    AppendMenuW(file, MF_STRING, ID_LOAD_RECORD, L"载入棋谱…");
    AppendMenuW(file, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(file, MF_STRING, ID_EXIT, L"退出");

    AppendMenuW(rulesetMenu, MF_STRING, ID_RULESET_NOPASS,
                L"无过手（阻挡规则；一方无子可落立刻终局）");
    AppendMenuW(rulesetMenu, MF_STRING, ID_RULESET_BLOCKING,
                L"阻挡规则（异色大子禁止相邻；无子可落时强制过手）");
    AppendMenuW(rulesetMenu, MF_STRING, ID_RULESET_CLASSIC, L"现行规则（无阻挡）");

    AppendMenuW(game, MF_STRING, ID_GAME_NEW, L"新建人机对局…\tCtrl+N");
    AppendMenuW(game, MF_STRING, ID_GAME_NEW_AI, L"新建 AI 对局…");
    AppendMenuW(game, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(game, MF_STRING | MF_GRAYED, ID_GAME_RESIGN, L"认输");
    AppendMenuW(game, MF_STRING | MF_GRAYED, ID_GAME_END, L"结束对局");

    AppendMenuW(analyse, MF_STRING, ID_AUTO_ANALYSIS, L"自动分析…");
    AppendMenuW(analyse, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(analyse, MF_STRING, ID_OWNERSHIP_OFF, L"不显示 ownership");
    AppendMenuW(analyse, MF_STRING, ID_OWNERSHIP_CURRENT, L"显示当前 ownership");
    AppendMenuW(analyse, MF_STRING, ID_OWNERSHIP_PREDICTED, L"显示预测 ownership");

    AppendMenuW(engine, MF_STRING, ID_ENGINE_OFF, L"不使用外部引擎");
    AppendMenuW(engine, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(engine, MF_STRING, ID_ENGINE_MCTS, L"MCTS（无网络）");
    // One entry per discovered model, filled in by populateModelMenu().
    AppendMenuW(engine, MF_POPUP | MF_STRING, reinterpret_cast<UINT_PTR>(model), L"MCTS + 网络(&N)");
    g_modelMenuPosition = GetMenuItemCount(engine) - 1;
    AppendMenuW(prob, MF_STRING, ID_PROB_V0, L"V0");
    AppendMenuW(prob, MF_STRING, ID_PROB_V4, L"V4");
    AppendMenuW(prob, MF_STRING, ID_PROB_V4E, L"V4-E");
    AppendMenuW(prob, MF_STRING, ID_PROB_V5, L"V5");
    AppendMenuW(engine, MF_POPUP | MF_STRING, reinterpret_cast<UINT_PTR>(prob), L"传统引擎(&P)");
    g_probMenuPosition = GetMenuItemCount(engine) - 1;
    AppendMenuW(engine, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(engine, MF_STRING, ID_ENGINE_PICK, L"选择引擎程序…");
    AppendMenuW(engine, MF_STRING, ID_ENGINE_AUTO, L"自动探测引擎");
    AppendMenuW(engine, MF_STRING, ID_ENGINE_INFO, L"引擎信息…");
    AppendMenuW(engine, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(engine, MF_STRING, ID_SETTINGS, L"设置（搜索量 / A值）…");

    AppendMenuW(help, MF_STRING, ID_GUIDE, L"使用指南");
    AppendMenuW(help, MF_STRING, ID_PROJECT_PAGE, L"打开项目主页");
    AppendMenuW(help, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(help, MF_STRING, ID_ABOUT, L"关于数弈");

    AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(file), L"文件(&F)");
    AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(game), L"对局(&G)");
    AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(rulesetMenu), L"规则(&R)");
    AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(analyse), L"分析(&A)");
    AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(engine), L"引擎(&E)");
    AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(help), L"帮助(&H)");
    SetMenu(hwnd, menu);
    g_menu = menu;
    g_gameMenu = game;
    g_analyseMenu = analyse;
    g_rulesetMenu = rulesetMenu;
    g_engineMenu = engine;
    g_modelMenu = model;
    g_probMenu = prob;
    scanModels();
    populateModelMenu();
    syncGameMenu();
    syncEngineChecks();
    syncRulesetChecks();
    syncOwnershipMenu();
}

LRESULT CALLBACK windowProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam) {
    switch (message) {
    case WM_CREATE:
        g_hwnd = hwnd;
        g_dpi = queryDpi();
        createFonts();
        createMenuBar(hwnd);
        SetTimer(hwnd, kFrameTimer, kFrameMs, nullptr);
        return 0;

    case WM_APP_RESET:
        resetGame();
        if (!g_pendingOpen.empty()) {
            const std::wstring path = g_pendingOpen;
            g_pendingOpen.clear();
            loadRecordFromPath(path);
        }
        return 0;

    case WM_TIMER:
        if (wParam == kFrameTimer) {
            // The window's own clock, 16 ms, whatever the engine's reporting rate is.
            // Draining is a non-blocking swap of the reader thread's queue; the
            // repaint below draws whatever state the caches hold at that moment.
            drainEngineLines();
            pumpHoverOwnership();
            // A side with a time budget asked for a search the engine will not end
            // by itself (an analysis has no clock), so the deadline turns into the
            // `stop` that ends it, and the reply carries the final numbers.
            if (g_gameDeadline != 0 && !g_gameStopPending &&
                static_cast<int>(GetTickCount() - g_gameDeadline) >= 0) {
                g_gameStopPending = true;
                sendTo(g_searchSlot, "stop");
            }
            // 自动分析's per-point clock has no engine-side answer either.
            if (g_auto.active && g_auto.deadline != 0 && !g_auto.stopPending &&
                static_cast<int>(GetTickCount() - g_auto.deadline) >= 0) {
                g_auto.stopPending = true;
                sendEngine("stop");
            }
            if ((g_engineChoice != EngineChoice::Off || aiGameRunning() || g_auto.active) &&
                (g_analysisOn || g_analysisStopping || g_enginePending)) {
                refresh();
            }
        }
        return 0;

    case WM_GETMINMAXINFO: {
        auto* info = reinterpret_cast<MINMAXINFO*>(lParam);
        info->ptMinTrackSize.x = scale(940);
        info->ptMinTrackSize.y = scale(680);
        return 0;
    }

    case WM_ERASEBKGND:
        return 1;

    case WM_PAINT: {
        PAINTSTRUCT paint;
        HDC dc = BeginPaint(hwnd, &paint);
        RECT client;
        GetClientRect(hwnd, &client);
        HDC memory = CreateCompatibleDC(dc);
        HBITMAP bitmap = CreateCompatibleBitmap(dc, client.right, client.bottom);
        HGDIOBJ old = SelectObject(memory, bitmap);
        paintAll(memory, client);
        BitBlt(dc, 0, 0, client.right, client.bottom, memory, 0, 0, SRCCOPY);
        SelectObject(memory, old);
        DeleteObject(bitmap);
        DeleteDC(memory);
        EndPaint(hwnd, &paint);
        return 0;
    }

    case WM_LBUTTONDOWN: {
        SetFocus(hwnd);
        // A click is not an interrupt by itself: `handleClick` reaches the record,
        // the board and the A stepper, and the ones that change something stop an
        // automatic run from inside (`goToNode`, `recordMove`, `setAValue`).  A
        // click on empty chrome leaves the run alone.
        POINT point{GET_X_LPARAM(lParam), GET_Y_LPARAM(lParam)};
        handleClick(point);
        return 0;
    }

    case WM_MOUSEMOVE: {
        POINT point{GET_X_LPARAM(lParam), GET_Y_LPARAM(lParam)};
        updateHover(point);
        // The hover clock starts with the move itself: landing on a mark is the
        // moment the settle delay is measured from, and the 100 ms analysis tick can
        // be that late.
        pumpHoverOwnership();
        TRACKMOUSEEVENT track{sizeof(TRACKMOUSEEVENT), TME_LEAVE, hwnd, 0};
        TrackMouseEvent(&track);
        return 0;
    }

    case WM_MOUSELEAVE:
        if (g_hoverCell != -1) {
            g_hoverCell = -1;
            // The pointer is off the board: tell the engine that nothing is hovered,
            // so its next analysis carries no stale map.  The cache stays -- its
            // maps are per cell and are right again when the pointer comes back.
            pumpHoverOwnership();
            refresh();
        }
        return 0;

    case WM_KEYUP:
        if (wParam != VK_CONTROL) break;
        pumpHoverOwnership();
        // The card's visibility changed; paint now instead of waiting for a tick or
        // for the engine to say something.
        refresh(true);
        return 0;

    case WM_MOUSEWHEEL: {
        // Wheel messages carry screen coordinates, unlike the mouse messages above.
        POINT point{GET_X_LPARAM(lParam), GET_Y_LPARAM(lParam)};
        ScreenToClient(hwnd, &point);
        Layout layout = computeLayout(hwnd);
        const int notches = GET_WHEEL_DELTA_WPARAM(wParam) / WHEEL_DELTA;
        // Over the record the wheel is a scrollbar, which is what a list under the
        // pointer is expected to do; everywhere else it steps through the game like
        // ↑/↓, because that is what the rest of the window is about.
        if (contains(layout.right, point)) {
            // Scrolling the list is not a change of position: an automatic run keeps
            // going while the user looks at the game it is working through.
            const TreeLayout tree = computeTreeLayout(layout, 0);
            const int visible = layout.right.bottom - (layout.right.top + scale(34));
            const int maximum = std::max(0, tree.contentHeight - visible + scale(20));
            g_treeScroll = std::clamp(g_treeScroll - notches * scale(38), 0, maximum);
            refresh();
        } else if (notches != 0) {
            stepRecord(notches > 0 ? -1 : 1);
        }
        return 0;
    }

    case WM_KEYDOWN: {
        switch (wParam) {
        case VK_CONTROL:
            pumpHoverOwnership();
            // The card is a lookup in the cached analysis: it can be painted in this
            // very message, with no engine round trip in front of it.
            refresh(true);
            return 0;
        case VK_SPACE:
            toggleAnalysis();
            return 0;
        case VK_OEM_COMMA:
            playAnalysisChoice();
            return 0;
        case VK_UP:
            stepRecord(-1);
            return 0;
        case VK_DOWN:
            stepRecord(1);
            return 0;
        case VK_DELETE:
            if (g_game.phase != GamePhase::Playing && g_record.current() != g_record.root()) {
                // Erasing remaps every node id, so nothing may hold one across it:
                // stop the analysis, the automatic run (whose list is made of ids)
                // and forget which node the analysis belonged to first.
                stopAutoAnalysis();
                sendEngineStopIfRunning();
                clearAnalysisState();
                g_record.erase(g_record.current());
                // The tree is no longer that game's: ids moved, and the node the
                // game ended on may be gone.
                g_game = GameSession();
                g_recordDirty = true;
                rebuildPosition();
                g_treeScroll = treeScrollFor(g_record.current());
                if (g_engineChoice != EngineChoice::Off && g_engineReady) syncEnginePosition();
                refresh(true);
            }
            return 0;
        default:
            break;
        }
        if (wParam >= '1' && wParam <= '9') {
            selectNumber(static_cast<int>(wParam - '0'));
            return 0;
        }
        if (wParam >= VK_NUMPAD1 && wParam <= VK_NUMPAD9) {
            selectNumber(static_cast<int>(wParam - VK_NUMPAD0));
            return 0;
        }
        return 0;
    }

    case WM_COMMAND:
        // A menu is not an interrupt: opening one, or a dialog that is then
        // dismissed, changes nothing about the position.  The commands that do
        // change something stop an automatic run from inside (`goToNode`, `newGame`,
        // `loadRecordFromText`, `setRuleset`, `setEngineChoice`, `setAValue`,
        // `startGame`), so the run keeps working while the user looks around.
        if (LOWORD(wParam) >= static_cast<UINT>(ID_MODEL_BASE) &&
            LOWORD(wParam) < static_cast<UINT>(ID_MODEL_LIMIT)) {
            selectModel(static_cast<int>(LOWORD(wParam)) - ID_MODEL_BASE);
            return 0;
        }
        switch (LOWORD(wParam)) {
        case ID_NEW_GAME: newGame(); return 0;
        case ID_EXIT: PostMessageW(hwnd, WM_CLOSE, 0, 0); return 0;
        case ID_SAVE_RECORD: saveRecordToFile(); return 0;
        case ID_LOAD_RECORD: loadRecordFromFile(); return 0;
        case ID_GAME_NEW: openGameDialog(); return 0;
        case ID_GAME_NEW_AI: openAiGameDialog(); return 0;
        case ID_GAME_RESIGN: endGame(GameEnd::Resign); return 0;
        case ID_GAME_END: endGame(GameEnd::Abandon); return 0;
        case ID_AUTO_ANALYSIS: openAutoAnalysisDialog(); return 0;
        case ID_OWNERSHIP_OFF: setOwnershipMode(OwnershipMode::Off); return 0;
        case ID_OWNERSHIP_CURRENT: setOwnershipMode(OwnershipMode::Current); return 0;
        case ID_OWNERSHIP_PREDICTED: setOwnershipMode(OwnershipMode::Predicted); return 0;
        case ID_RULESET_CLASSIC: setRuleset(Ruleset::Classic); return 0;
        case ID_RULESET_BLOCKING: setRuleset(Ruleset::Blocking); return 0;
        case ID_RULESET_NOPASS: setRuleset(Ruleset::NoPass); return 0;
        case ID_ENGINE_OFF: setEngineChoice(EngineChoice::Off); return 0;
        case ID_ENGINE_MCTS: setEngineChoice(EngineChoice::Mcts); return 0;
        case ID_ENGINE_MCTS_NN: setEngineChoice(EngineChoice::MctsNn); return 0;
        case ID_PROB_V0: setProbMode(ProbMode::V0); return 0;
        case ID_PROB_V4: setProbMode(ProbMode::V4); return 0;
        case ID_PROB_V4E: setProbMode(ProbMode::V4E); return 0;
        case ID_PROB_V5: setProbMode(ProbMode::V5); return 0;
        case ID_ENGINE_PICK: pickEngineProgram(); return 0;
        case ID_ENGINE_AUTO: useAutoEngine(); return 0;
        case ID_ENGINE_INFO: showEngineInfo(); return 0;
        case ID_MODEL_RESCAN: {
            scanModels();
            const int index = modelIndexFor(g_nnModelPath);
            if (index < 0) g_nnModelPath.clear();
            populateModelMenu();
            syncModelChecks();
            refresh();
            return 0;
        }
        case ID_SETTINGS: openSettings(); return 0;
        case ID_A_PLUS: setAValue(g_aValue + kAValueStep); return 0;
        case ID_A_MINUS: setAValue(g_aValue - kAValueStep); return 0;
        case ID_GUIDE: showGuide(); return 0;
        case ID_PROJECT_PAGE: openProjectPage(); return 0;
        case ID_ABOUT: showAbout(); return 0;
        default: break;
        }
        break;

    // Closing is the one way out: 退出 and the window's X both land here, and an
    // unsaved record gets one chance to survive before the window goes.
    case WM_CLOSE:
        if (g_game.phase == GamePhase::Playing) endGame(GameEnd::Abandon);  // saved to 对局/
        if (!confirmClose()) return 0;
        DestroyWindow(hwnd);
        return 0;

    case WM_DESTROY:
        KillTimer(hwnd, kFrameTimer);
        g_engineClient.stop();
        stopAiEngines();
        destroyFonts();
        PostQuitMessage(0);
        return 0;

    default:
        break;
    }
    return DefWindowProcW(hwnd, message, wParam, lParam);
}

} // namespace

// Headless check of the model menu: `shuyi.exe --dump-models out.txt` writes the
// exact entry list the MCTS+NN submenu builds, so the scan can be tested without
// a screenshot or a GUI session.
bool dumpEngineChoice(const std::string& path) {
    loadSettings();
    std::FILE* file = fopenUtf8(path, "w");
    if (!file) return false;
    char dirUtf8[MAX_PATH * 2] = "";
    WideCharToMultiByte(CP_UTF8, 0, engineClientDirectory().c_str(), -1, dirUtf8, sizeof(dirUtf8),
                        nullptr, nullptr);
    std::fprintf(file, "exeDir=%s", dirUtf8);
    std::fputc(10, file);
    {
        char probePath[MAX_PATH * 2] = "";
        const std::wstring guess = engineClientDirectory() + L"/shuyi_engine.exe";
        WideCharToMultiByte(CP_UTF8, 0, guess.c_str(), -1, probePath, sizeof(probePath), nullptr,
                            nullptr);
        std::fprintf(file, "guess=%s exists=%d", probePath,
                     GetFileAttributesW(guess.c_str()) == INVALID_FILE_ATTRIBUTES ? 0 : 1);
        std::fputc(10, file);
    }
    std::vector<std::wstring> candidates = engineCandidates();
    for (const std::wstring& tried : enginePathsTried()) {
        char utf8[MAX_PATH * 2] = "";
        WideCharToMultiByte(CP_UTF8, 0, tried.c_str(), -1, utf8, sizeof(utf8), nullptr, nullptr);
        std::fprintf(file, "try %d %s",
                     GetFileAttributesW(tried.c_str()) == INVALID_FILE_ATTRIBUTES ? 0 : 1, utf8);
        std::fputc(10, file);
    }
    std::fprintf(file, "candidates=%zu", candidates.size());
    std::fputc(10, file);
    for (const std::wstring& candidate : candidates) {
        const EngineProbe probe = probeEngine(candidate);
        char utf8[MAX_PATH * 2] = "";
        WideCharToMultiByte(CP_UTF8, 0, candidate.c_str(), -1, utf8, sizeof(utf8), nullptr, nullptr);
        std::fprintf(file, "%s    %s", probe.answered ? probe.backend.c_str() : "no-reply", utf8);
        std::fputc(10, file);
    }
    for (const std::wstring& candidate : onnxEngineCandidates()) {
        const EngineProbe probe = probeEngine(candidate);
        char utf8[MAX_PATH * 2] = "";
        WideCharToMultiByte(CP_UTF8, 0, candidate.c_str(), -1, utf8, sizeof(utf8), nullptr, nullptr);
        std::fprintf(file, "onnx %s\t%s",
                     probe.answered ? (probe.engine.empty() ? probe.backend.c_str()
                                                             : probe.engine.c_str())
                                    : "no-reply",
                     utf8);
        std::fputc(10, file);
    }
    const std::wstring setting = g_enginePath.empty() ? std::wstring(L"(auto)") : g_enginePath;
    {
        char utf8[MAX_PATH * 2] = "";
        WideCharToMultiByte(CP_UTF8, 0, setting.c_str(), -1, utf8, sizeof(utf8), nullptr, nullptr);
        std::fprintf(file, "setting=%s", utf8);
        std::fputc(10, file);
    }
    const std::wstring chosen = g_enginePath.empty() ? chooseEnginePath() : g_enginePath;
    if (!chosen.empty()) {
        char utf8[MAX_PATH * 2] = "";
        WideCharToMultiByte(CP_UTF8, 0, chosen.c_str(), -1, utf8, sizeof(utf8), nullptr, nullptr);
        std::fprintf(file, "chosen=%s", utf8);
        std::fputc(10, file);
    }
    std::fclose(file);
    return true;
}

bool dumpModelMenu(const std::string& path) {
    g_modelMenu = CreatePopupMenu();
    scanModels();
    populateModelMenu();
    std::FILE* file = shuyi::fopenUtf8(path, "w");
    if (!file) return false;
    const int count = static_cast<int>(GetMenuItemCount(g_modelMenu));
    std::fprintf(file, "models=%d\n", static_cast<int>(g_modelList.size()));
    for (int position = 0; position < count; ++position) {
        wchar_t label[512] = L"";
        GetMenuStringW(g_modelMenu, static_cast<UINT>(position), label, 512, MF_BYPOSITION);
        const UINT id = GetMenuItemID(g_modelMenu, position);
        // The labels are Chinese, so print UTF-8 explicitly: %ls goes through the
        // C locale and stops at the first character it cannot represent.
        char utf8[2048] = "";
        WideCharToMultiByte(CP_UTF8, 0, label, -1, utf8, sizeof(utf8), nullptr, nullptr);
        std::fprintf(file, "%u\t%s\n", id, utf8);
    }
    std::fclose(file);
    DestroyMenu(g_modelMenu);
    g_modelMenu = nullptr;
    return true;
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR commandLine, int showCommand) {
    g_instance = instance;
    SetProcessDPIAware();
    g_dpi = queryDpi();
    loadSettings();
    // The position starts from the persisted rule set instead of the compiled-in
    // default, so a package can ship "blocking" by shipping its shuyi-ui.ini.
    g_position.setRuleset(g_ruleset);

    if (commandLine && std::wstring(commandLine).find(L"--dump-engine") != std::wstring::npos) {
        std::wstring argument = commandLine;
        const std::wstring flag = L"--dump-engine";
        const std::size_t at = argument.find(flag);
        std::wstring tail = argument.substr(at + flag.size());
        while (!tail.empty() && (tail.front() == L' ' || tail.front() == L'\t')) tail.erase(0, 1);
        std::string out = "engine_choice.txt";
        if (!tail.empty()) {
            const int needed =
                WideCharToMultiByte(CP_UTF8, 0, tail.c_str(), -1, nullptr, 0, nullptr, nullptr);
            if (needed > 1) {
                out.assign(static_cast<std::size_t>(needed - 1), '\0');
                WideCharToMultiByte(CP_UTF8, 0, tail.c_str(), -1, out.data(), needed, nullptr,
                                    nullptr);
            }
        }
        return dumpEngineChoice(out) ? 0 : 1;
    }
    if (commandLine && std::wstring(commandLine).find(L"--dump-models") != std::wstring::npos) {
        std::wstring argument = commandLine;
        const std::wstring flag = L"--dump-models";
        const std::size_t at = argument.find(flag);
        std::wstring tail = argument.substr(at + flag.size());
        while (!tail.empty() && (tail.front() == L' ' || tail.front() == L'\t')) tail.erase(0, 1);
        // The command line is UTF-16; the path may contain Chinese characters, so
        // convert it properly instead of narrowing code unit by code unit.
        std::string dumpPath = "ui_models.txt";
        if (!tail.empty()) {
            const int needed =
                WideCharToMultiByte(CP_UTF8, 0, tail.c_str(), -1, nullptr, 0, nullptr, nullptr);
            if (needed > 1) {
                dumpPath.assign(static_cast<std::size_t>(needed - 1), '\0');
                WideCharToMultiByte(CP_UTF8, 0, tail.c_str(), -1, dumpPath.data(), needed, nullptr,
                                    nullptr);
            }
        }
        const bool ok = dumpModelMenu(dumpPath);
        return ok ? 0 : 1;
    }

    // `shuyi.exe --open game.syp` loads a record; a .syp file association uses it.
    std::wstring openPath;
    if (commandLine) {
        const std::wstring argument(commandLine);
        const std::wstring flag = L"--open";
        const std::size_t at = argument.find(flag);
        if (at != std::wstring::npos) {
            std::wstring tail = argument.substr(at + flag.size());
            while (!tail.empty() && (tail.front() == L' ' || tail.front() == L'	')) tail.erase(0, 1);
            if (tail.size() > 1 && tail.front() == L'"' && tail.back() == L'"') {
                tail = tail.substr(1, tail.size() - 2);
            }
            openPath = tail;
        }
    }

    WNDCLASSEXW windowClass{};
    windowClass.cbSize = sizeof(windowClass);
    windowClass.style = CS_HREDRAW | CS_VREDRAW;
    windowClass.lpfnWndProc = windowProc;
    windowClass.hInstance = instance;
    windowClass.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    windowClass.hIcon = LoadIconW(nullptr, MAKEINTRESOURCEW(32512));
    windowClass.hIconSm = LoadIconW(nullptr, MAKEINTRESOURCEW(32512));
    windowClass.hbrBackground = nullptr;
    windowClass.lpszClassName = L"ShuyiNativeWindow";
    if (!RegisterClassExW(&windowClass)) return 1;

    // Second class for the settings popup: it must not run the board painting
    // code, so it has its own tiny window procedure.
    WNDCLASSEXW settingsClass = windowClass;
    settingsClass.lpfnWndProc = settingsProc;
    settingsClass.style = CS_HREDRAW | CS_VREDRAW;
    settingsClass.lpszClassName = kSettingsClass;
    if (!RegisterClassExW(&settingsClass)) return 1;

    // The same for the new-game dialog.
    WNDCLASSEXW gameClass = windowClass;
    gameClass.lpfnWndProc = gameProc;
    gameClass.lpszClassName = kGameClass;
    if (!RegisterClassExW(&gameClass)) return 1;

    // And for the AI-vs-AI one.
    WNDCLASSEXW aiGameClass = windowClass;
    aiGameClass.lpfnWndProc = aiGameProc;
    aiGameClass.lpszClassName = kAiGameClass;
    if (!RegisterClassExW(&aiGameClass)) return 1;

    // And for 自动分析.
    WNDCLASSEXW autoClass = windowClass;
    autoClass.lpfnWndProc = autoProc;
    autoClass.lpszClassName = kAutoClass;
    if (!RegisterClassExW(&autoClass)) return 1;

    RECT windowRect{0, 0, scale(1120), scale(800)};
    AdjustWindowRectEx(&windowRect, WS_OVERLAPPEDWINDOW, TRUE, 0);
    const int width = windowRect.right - windowRect.left;
    const int height = windowRect.bottom - windowRect.top;
    RECT workArea{};
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &workArea, 0);
    const int x = workArea.left + ((workArea.right - workArea.left) - width) / 2;
    const int y = workArea.top + ((workArea.bottom - workArea.top) - height) / 2;

    g_hwnd = CreateWindowExW(0, windowClass.lpszClassName, L"数弈 — 数字落子棋",
                             WS_OVERLAPPEDWINDOW, x, y, width, height, nullptr, nullptr, instance,
                             nullptr);
    if (!g_hwnd) return 1;

    ShowWindow(g_hwnd, showCommand);
    UpdateWindow(g_hwnd);
    // The main window has no text field, and Space is its analysis switch.  An
    // input method that is left associated with it can eat the key before
    // WM_KEYDOWN, so detach the IME here; the dialogs keep their own, where the
    // edit boxes do want it.
    ImmAssociateContext(g_hwnd, nullptr);
    SetForegroundWindow(g_hwnd);
    SetFocus(g_hwnd);
    PostMessageW(g_hwnd, WM_APP_RESET, 0, 0);
    g_pendingOpen = openPath;

    // Ctrl+S saves the record, Ctrl+N starts a game.  The menu says so next to
    // each command, which is where a user looks for a chord.
    ACCEL keys[] = {{static_cast<BYTE>(FVIRTKEY | FCONTROL), 'S', ID_SAVE_RECORD},
                    {static_cast<BYTE>(FVIRTKEY | FCONTROL), 'N', ID_GAME_NEW}};
    HACCEL accelerators = CreateAcceleratorTableW(keys, 2);

    // If an engine is discoverable next to the window, load it now so analysis is
    // one keypress away.  A package ships no weights, so "an engine but no model"
    // is a normal state: it must open quietly with the engine off, not greet the
    // user with an error dialog for a file they were never given.
    const std::wstring bootEngine = g_enginePath.empty() ? chooseEnginePath() : g_enginePath;
    if (!bootEngine.empty()) {
        const EngineProbe probe = probeEngine(bootEngine);
        if (probe.answered && probe.proto == std::to_string(kUiProtocolVersion)) {
            const bool onnx = probe.engine == "numerith_onnx";
            const std::string defaultModel = defaultModelPath(onnx);
            if (!defaultModel.empty()) {
                g_nnModelPath = defaultModel;
                g_engineChoice = EngineChoice::MctsNn;
                if (!startEngineProcess()) {
                    g_engineChoice = EngineChoice::Off;
                    g_engineReady = false;
                }
                syncEngineChecks();
            } else {
                g_engineMessage = onnx
                                     ? L"没有 .onnx 模型：放进 model/ 或 引擎 → 重新扫描模型目录"
                                     : L"没有模型：把 .bin 放进 models/（ONNX 模型从 引擎 菜单选择）";
            }
        }
    }

    MSG message{};
    while (GetMessageW(&message, nullptr, 0, 0) > 0) {
        if (accelerators && TranslateAcceleratorW(g_hwnd, accelerators, &message)) continue;
        TranslateMessage(&message);
        DispatchMessageW(&message);
    }
    if (accelerators) DestroyAcceleratorTable(accelerators);
    return static_cast<int>(message.wParam);
}
