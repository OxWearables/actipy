Usage
=====

Prerequisite
------------

Python 3.8 or greater is required.

.. code-block:: console

    $ python --version  # or python3 --version

**Starting with actipy 4.0.0**, you can install actipy and read all supported
device files without Java. With earlier versions, reading Axivity, ActiGraph,
or GENEActiv files requires a Java 8 or newer runtime, such as OpenJDK.


Installation
------------

.. code-block:: console

    $ pip install actipy


Basic example
-------------

Pass the file path positionally or as ``input_file=``. All options are
keyword-only. For example, update ``read_device(path, 20)`` to
``read_device(path, lowpass_hz=20)``.

Process an Axivity file (.cwa):

.. code-block:: python

    import actipy

    data, info = actipy.read_device("sample.cwa.gz",
                                    lowpass_hz=20,
                                    calibrate_gravity=True,
                                    detect_nonwear=True,
                                    resample_hz=50)

Output:

.. code-block:: none

    data [pandas.DataFrame]
                                    x         y         z  temperature
    time
    2014-05-07 13:29:50.430 -0.513936  0.070043  1.671264    20.000000
    2014-05-07 13:29:50.440 -0.233910 -0.586894  0.081946    20.000000
    2014-05-07 13:29:50.450 -0.080303 -0.951132 -0.810433    20.000000
    2014-05-07 13:29:50.460 -0.067221 -0.976200 -0.864934    20.000000
    2014-05-07 13:29:50.470 -0.109617 -0.857322 -0.508587    20.000000
    ...                           ...       ...       ...          ...

    info [dict]
    Filename                 : data/sample.cwa.gz
    Filesize(MB)             : 69.4
    Device                   : Axivity
    DeviceID                 : 13110
    ReadErrors               : 0
    SampleRate               : 100.0
    ReadOK                   : 1
    StartTime                : 2014-05-07 13:29:50
    EndTime                  : 2014-05-13 09:50:33
    NumTicks                 : 51391800
    WearTime(days)           : 5.847725231481482
    NumInterrupts            : 1
    ResampleRate             : 100.0
    NumTicksAfterResample    : 25262174
    LowpassOK                : 1
    LowpassCutoff(Hz)        : 20.0
    CalibErrorBefore(mg)     : 82.95806873592024
    CalibErrorAfter(mg)      : 4.434966371604519
    CalibOK                  : 1
    NonwearTime(days)        : 0.0
    NumNonwearEpisodes       : 0
    ...


CSV and pickle files
....................
:code:`actipy.read_device` applies the same processing pipeline to CSV files
holding columns :code:`time,x,y,z`. Optional readings in
:code:`temperature` and :code:`light` are kept. Nonnumeric readings in those
columns are treated as missing with a warning. If a row with acceleration
lacks temperature, gravity calibration uses XYZ alone. Wear time is based on
XYZ availability.
Pandas pickle files require
:code:`allow_pickle=True`. Enable it only for files from trusted sources
because unpickling can execute arbitrary code.

.. code-block:: python

    import actipy

    data, info = actipy.read_device("sample.csv.gz")

    # CSV with differently named columns (given in time,x,y,z order)
    data, info = actipy.read_device("sample.csv", csv_txyz="timestamp,ax,ay,az")

    # Unix epoch timestamps in milliseconds
    data, info = actipy.read_device("sample.csv", csv_time_unit="ms")

    # Pickle from a trusted source
    data, info = actipy.read_device("sample.pkl", allow_pickle=True)

CSV and pickle files support gzip, ZIP, bzip2, XZ, and legacy LZMA compression.
By default the sample rate is inferred from the most common time step. Inferred
rates of at least 1 Hz are rounded to the nearest integer. Pass a positive
finite :code:`csv_sample_rate` to set it explicitly, or pass :code:`0` to infer it.

For CSV and pickle, :code:`csv_time_unit` (:code:`'s'`, :code:`'ms'`,
:code:`'us'` or :code:`'ns'`) is required for numeric Unix timestamps.
Backward timestamps raise an error by default. Pass
:code:`csv_sort_timestamps=True` to reorder shuffled rows whose timestamps
already identify unambiguous instants.
Resolve repeated local times from daylight saving changes and convert them
to UTC before reading.

Custom data format
..................
If you have data in another format and still want to leverage the
data processing routines (low-pass filtering, calibration, non-wear detection
and resampling), you can do it by converting your data to a Pandas dataframe and
using :code:`actipy.process`.

Pass ``data`` positionally or by keyword. The sample rate is required and
must be passed by name, as must all processing options. For example, update
``process(data, 100, 20)`` to ``process(data, sample_rate=100, lowpass_hz=20)``.

.. code-block:: python

    import actipy

    data, info = actipy.process(data, sample_rate=100,
                                lowpass_hz=20,
                                calibrate_gravity=True,
                                detect_nonwear=True,
                                resample_hz=50)

See the :doc:`API reference <api>`.


Fine-tune processing
....................
You can access the individual processing routines at
:code:`actipy.processing.*` for more fine-grained control.

.. code-block:: python

    import actipy.processing as P

    data, info_calib = P.calibrate_gravity(data, calib_cube=0.2)
    data, info_nonwear = P.flag_nonwear(data, patience='2h')

See the :doc:`API reference <api>`.
