# Interactive SPI & I2C visualizer
# Requirements: matplotlib (preinstalled in this notebook runtime)
#
# How to use:
# - A window will pop up with a timing diagram.
# - Use the radio buttons on the right to switch between SPI and I2C.
# - For SPI: choose CPOL/CPHA (modes 0–3) and bit order.
# - For I2C: edit the Address/Data text boxes, press Enter, then "Render".
# - The figure always shows ONE chart (no subplots) with stacked waveforms.
#
# Notes:
# - This is a didactic visualization of signal timing; it is not a logic analyzer.
# - Scaling is arbitrary to make edges and bits clearly visible.

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Button, TextBox

# -------------------------- Utility helpers --------------------------

def step(times, levels):
    """
    Build a step waveform from (t0,t1,...) and (l0,l1,...)
    Returns expanded time & value arrays suitable for plt.plot to emulate steps.
    """
    xt = []
    yt = []
    for i in range(len(times)-1):
        t0, t1 = times[i], times[i+1]
        v0 = levels[i]
        xt += [t0, t1]
        yt += [v0, v0]
    return np.array(xt), np.array(yt)

def bitstream_bits(byte, bitorder='MSB'):
    bits = []
    if bitorder.upper() == 'MSB':
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)
    else:
        for i in range(8):
            bits.append((byte >> i) & 1)
    return bits

def stack_y(y, offset):
    return y + offset

def draw_grid(ax, t_end):
    ax.set_xlim(0, t_end)
    ax.set_ylim(-0.5, 5.5)
    ax.set_xlabel("Time (arb. units)")
    ax.set_yticks([0,1,2,3,4,5])
    ax.set_yticklabels(["", "", "", "", "", ""])
    ax.grid(True, which="both", axis="x", linestyle="--", alpha=0.3)

# -------------------------- I2C generator ----------------------------

def gen_i2c(address_7bit=0x3C, write=True, data_byte=0xA5):
    """
    Generate I2C timing for: START, 7-bit address + R/W, ACK, 8 data bits, ACK, STOP.
    Returns dict of channel->(x,y) step arrays.
    """
    # Timing base units
    t = 0.0
    T = 1.0  # one SCL period
    eps = 0.1  # small edge time to visualize start/stop

    times = [0.0]
    scl_levels = []
    sda_levels = []

    def push(duration, scl, sda):
        nonlocal t
        times.append(t + duration)
        scl_levels.append(scl)
        sda_levels.append(sda)
        t += duration

    # Idle: both high
    push(T, 1, 1)

    # START: SDA fall while SCL high
    push(eps, 1, 0)

    # Address (7 bits) + R/W
    addr_bits = bitstream_bits(address_7bit, bitorder='MSB')
    rw_bit = 0 if write else 1
    frame = addr_bits + [rw_bit]

    for b in frame:
        # SCL low phase (data stable while SCL low-to-high edge samples it)
        push(T/2, 0, b)
        # Rising edge & high phase: sampling
        push(T/2, 1, b)

    # ACK bit (from slave): pull SDA low during ACK window
    push(T/2, 0, 0)  # prepare
    push(T/2, 1, 0)  # ACK sampled

    # DATA byte (8 bits, MSB first by spec)
    data_bits = bitstream_bits(data_byte, bitorder='MSB')
    for b in data_bits:
        push(T/2, 0, b)
        push(T/2, 1, b)

    # ACK after data
    push(T/2, 0, 0)
    push(T/2, 1, 0)

    # STOP: SDA rise while SCL high
    push(T/2, 1, 0)
    push(eps, 1, 1)

    # Build step arrays
    x_scl, y_scl = step(times, [1] + scl_levels)
    x_sda, y_sda = step(times, [1] + sda_levels)

    chans = {
        "SCL": (x_scl, stack_y(y_scl, 4)),
        "SDA": (x_sda, stack_y(y_sda, 3)),
    }
    annotations = [
        ("START", times[1], 4.9),
        ("ADDR+R/W", times[1] + 4*T, 5.2),
        ("ACK", times[1] + 9*T, 5.2),
        ("DATA", times[1] + 10*T, 5.2),
        ("ACK", times[1] + 19*T, 5.2),
        ("STOP", times[-2], 4.9),
    ]

    return chans, t + eps, annotations

# -------------------------- SPI generator ----------------------------

def gen_spi(byte_mosi=0xA5, byte_miso=0x3C, cpol=0, cpha=0, bitorder='MSB'):
    """
    Generate SPI timing for one 8-bit transfer with given CPOL/CPHA and bit order.
    Channels: SS (active low), SCLK, MOSI, MISO
    """
    t = 0.0
    T = 1.0  # one clock period

    times = [0.0]
    ss_levels = []
    sclk_levels = []
    mosi_levels = []
    miso_levels = []

    def push(duration, ss, sclk, mosi, miso):
        nonlocal t
        times.append(t + duration)
        ss_levels.append(ss)
        sclk_levels.append(sclk)
        mosi_levels.append(mosi)
        miso_levels.append(miso)
        t += duration

    idle_clk = 1 if cpol else 0

    # Idle
    push(T, 1, idle_clk, 0, 0)

    # Assert SS low
    push(0.2, 0, idle_clk, 0, 0)

    # Prepare bits
    mosi_bits = bitstream_bits(byte_mosi, bitorder=bitorder)
    miso_bits = bitstream_bits(byte_miso, bitorder=bitorder)

    # For CPHA=0: data valid on leading edge; CPHA=1: valid on trailing edge.
    # We will toggle clock each half period.
    for i in range(8):
        bit_mosi = mosi_bits[i]
        bit_miso = miso_bits[i]

        # Half-cycle 1
        if cpha == 0:
            # Data should be valid before the leading edge
            push(T/2, 0, idle_clk, bit_mosi, bit_miso)
            # Toggle to leading edge
            clk = 1 - idle_clk
            push(1e-3, 0, clk, bit_mosi, bit_miso)  # edge
            # Hold after edge
            push(T/2 - 1e-3, 0, clk, bit_mosi, bit_miso)
        else:
            # CPHA=1: first half-cycle is "setup"; sample on trailing edge
            push(T/2, 0, idle_clk, bit_mosi, bit_miso)
            # Toggle to leading edge (no sample yet)
            clk = 1 - idle_clk
            push(1e-3, 0, clk, bit_mosi, bit_miso)
            push(T/2 - 1e-3, 0, clk, bit_mosi, bit_miso)

        # Half-cycle 2 (toggle back)
        clk2 = idle_clk
        push(1e-3, 0, clk2, bit_mosi, bit_miso)
        push(T/2 - 1e-3, 0, clk2, bit_mosi, bit_miso)

    # Deassert SS
    push(0.2, 1, idle_clk, 0, 0)

    # Build step arrays
    x_ss,   y_ss   = step(times, [1] + ss_levels)
    x_sclk, y_sclk = step(times, [idle_clk] + sclk_levels)
    x_mosi, y_mosi = step(times, [0] + mosi_levels)
    x_miso, y_miso = step(times, [0] + miso_levels)

    chans = {
        "SS":   (x_ss,   stack_y(y_ss,   5)),
        "SCLK": (x_sclk, stack_y(y_sclk, 4)),
        "MOSI": (x_mosi, stack_y(y_mosi, 3)),
        "MISO": (x_miso, stack_y(y_miso, 2)),
    }
    annotations = [
        (f"SPI Mode {cpol*2 + cpha} (CPOL={cpol}, CPHA={cpha})", times[1], 5.4),
        ("Transfer (8 bits)", times[2], 5.2),
    ]
    return chans, t, annotations

# -------------------------- Plotting UI ------------------------------

class ProtocolVisualizer:
    def __init__(self):
        # Figure with a single Axes for waveforms
        self.fig, self.ax = plt.subplots(figsize=(11, 5))
        plt.subplots_adjust(left=0.07, right=0.75, top=0.93, bottom=0.15)

        # Default params
        self.protocol = "I2C"
        self.i2c_addr = 0x3C
        self.i2c_data = 0xA5
        self.i2c_write = True
        self.spi_cpol = 0
        self.spi_cpha = 0
        self.spi_bitorder = "MSB"
        self.spi_mosi = 0xA5
        self.spi_miso = 0x3C

        # UI controls (on the right)
        ax_proto = plt.axes([0.78, 0.60, 0.20, 0.28])
        self.rb_proto = RadioButtons(ax_proto, ('I2C', 'SPI'), active=0)
        self.rb_proto.on_clicked(self._on_proto)

        # SPI controls
        ax_cpol = plt.axes([0.78, 0.50, 0.20, 0.08])
        self.rb_cpol = RadioButtons(ax_cpol, ('CPOL=0', 'CPOL=1'), active=0)
        self.rb_cpol.on_clicked(self._on_cpol)

        ax_cpha = plt.axes([0.78, 0.40, 0.20, 0.08])
        self.rb_cpha = RadioButtons(ax_cpha, ('CPHA=0', 'CPHA=1'), active=0)
        self.rb_cpha.on_clicked(self._on_cpha)

        ax_order = plt.axes([0.78, 0.32, 0.20, 0.06])
        self.rb_order = RadioButtons(ax_order, ('MSB', 'LSB'), active=0)
        self.rb_order.on_clicked(self._on_order)

        # I2C text boxes
        ax_addr = plt.axes([0.78, 0.22, 0.10, 0.05])
        self.tb_addr = TextBox(ax_addr, 'I2C Addr (hex): ', initial=hex(self.i2c_addr))
        ax_data = plt.axes([0.90, 0.22, 0.08, 0.05])
        self.tb_data = TextBox(ax_data, 'Data: ', initial=hex(self.i2c_data))

        # Render button (common apply)
        ax_btn = plt.axes([0.78, 0.12, 0.20, 0.06])
        self.btn_render = Button(ax_btn, 'Render')
        self.btn_render.on_clicked(self._on_render)

        # SPI bytes
        ax_mosi = plt.axes([0.78, 0.05, 0.10, 0.05])
        self.tb_mosi = TextBox(ax_mosi, 'MOSI: ', initial=hex(self.spi_mosi))
        ax_miso = plt.axes([0.90, 0.05, 0.08, 0.05])
        self.tb_miso = TextBox(ax_miso, 'MISO: ', initial=hex(self.spi_miso))

        self._render()

    # -------- event handlers --------
    def _on_proto(self, label):
        self.protocol = label
        self._render()

    def _on_cpol(self, label):
        self.spi_cpol = 0 if '0' in label else 1
        self._render()

    def _on_cpha(self, label):
        self.spi_cpha = 0 if '0' in label else 1
        self._render()

    def _on_order(self, label):
        self.spi_bitorder = label
        self._render()

    def _on_render(self, event):
        # Parse text boxes safely
        try:
            self.i2c_addr = int(self.tb_addr.text, 16) if self.tb_addr.text else self.i2c_addr
        except Exception:
            pass
        try:
            self.i2c_data = int(self.tb_data.text, 16) if self.tb_data.text else self.i2c_data
        except Exception:
            pass
        try:
            self.spi_mosi = int(self.tb_mosi.text, 16) if self.tb_mosi.text else self.spi_mosi
        except Exception:
            pass
        try:
            self.spi_miso = int(self.tb_miso.text, 16) if self.tb_miso.text else self.spi_miso
        except Exception:
            pass
        self._render()

    # -------- renderer --------
    def _render(self):
        self.ax.cla()
        title = ""

        if self.protocol == "I2C":
            chans, t_end, annotations = gen_i2c(self.i2c_addr, True, self.i2c_data)
            title = f"I2C Demonstration — Address 0x{self.i2c_addr:02X} (Write), Data 0x{self.i2c_data:02X}"
        else:
            chans, t_end, annotations = gen_spi(
                self.spi_mosi, self.spi_miso,
                cpol=self.spi_cpol, cpha=self.spi_cpha, bitorder=self.spi_bitorder
            )
            mode = self.spi_cpol * 2 + self.spi_cpha
            title = f"SPI Demonstration — Mode {mode}, Bit order {self.spi_bitorder}, MOSI 0x{self.spi_mosi:02X}, MISO 0x{self.spi_miso:02X}"

        # Plot stacked waveforms in a single Axes
        y_positions = []
        for i, (name, (x, y)) in enumerate(chans.items()):
            self.ax.plot(x, y, drawstyle="steps-post", label=name)
            # label at left
            y_positions.append((name, y[0]))
        draw_grid(self.ax, t_end)

        # Place left-side channel labels
        for name, y0 in y_positions:
            self.ax.text(0.02, y0 + 0.1, name, va="bottom", ha="left", fontsize=10,
                         bbox=dict(boxstyle="round,pad=0.2", alpha=0.15))

        # Top annotations
        for txt, tx, ty in annotations:
            self.ax.text(tx, ty, txt, fontsize=10, ha="left", va="bottom")

        self.ax.set_title(title, pad=12)
        self.ax.legend(loc="lower right", framealpha=0.3)

        self.fig.canvas.draw_idle()


# Launch the visualizer
viz = ProtocolVisualizer()
plt.show()
