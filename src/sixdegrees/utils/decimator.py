#!/bin/python3

"""
Decimation Module

This module provides a class for preparing and processing data for Sagnac demodulation,
including proper decimation with cascading anti-aliasing filters.

Author: Andreas Brotzer
"""

import numpy as np
from scipy import signal
from obspy import Stream, Trace
from typing import Union, Tuple, Optional, List

class Decimator:
    """
    Class for decimation of data.
    
    This class provides methods for decimation, filtering, and general
    signal processing needed before data processing.
    
    Attributes
    ----------
    target_freq : float
        Target sampling frequency in Hz
    detrend : bool
        Whether to apply linear detrending
    taper : bool
        Whether to apply cosine tapering
    taper_fraction : float
        Fraction of data to taper at each end
    filter_before_decim : bool
        Whether to apply bandpass filter before decimation
    filter_after_decim : bool
        Whether to apply bandpass filter after decimation
    filter_freq : tuple of float
        Bandpass filter frequencies (freqmin, freqmax)
    """
    
    def __init__(self,
                 target_freq: float = 1.0,
                 detrend: bool = True,
                 taper: bool = True,
                 taper_fraction: float = 0.05,
                 filter_before_decim: bool = True,
                 filter_after_decim: bool = True,
                 filter_freq: Optional[Tuple[float, float]] = None):
        """
        Initialize the Decimator.
        
        Parameters
        ----------
        target_freq : float, optional
            Target sampling frequency in Hz (default 1.0)
        detrend : bool, optional
            Apply linear detrend before processing (default True)
        taper : bool, optional
            Apply cosine taper before filtering (default True)
        taper_fraction : float, optional
            Taper fraction at each end (default 0.05)
        filter_before_decim : bool, optional
            Apply bandpass filter before decimation (default True)
        filter_after_decim : bool, optional
            Apply bandpass filter after decimation (default True)
        filter_freq : tuple of float, optional
            Bandpass filter frequencies (freqmin, freqmax)
            If None, will be set based on target frequency
        """
        self.target_freq = target_freq
        self.detrend = detrend
        self.taper = taper
        self.taper_fraction = taper_fraction
        self.filter_before_decim = filter_before_decim
        self.filter_after_decim = filter_after_decim
        
        # Set default filter frequencies if not provided
        if filter_freq is None:
            nyquist = target_freq / 2.0
            self.filter_freq = (nyquist * 0.01, nyquist * 0.8)
        else:
            self.filter_freq = filter_freq
    
    @staticmethod
    def _get_prime_factors(n: int) -> List[int]:
        """
        Get prime factors of a number.
        
        Parameters
        ----------
        n : int
            Number to factorize
            
        Returns
        -------
        list of int
            List of prime factors
        """
        factors = []
        d = 2
        while n > 1:
            while n % d == 0:
                factors.append(d)
                n //= d
            d += 1
            if d * d > n:
                if n > 1:
                    factors.append(n)
                break
        return factors
    
    def decimate_trace(self, tr: Trace) -> Trace:
        """
        Decimate a trace to target frequency using cascading anti-aliasing filters.
        
        Parameters
        ----------
        tr : obspy.core.trace.Trace
            Input trace to decimate
            
        Returns
        -------
        obspy.core.trace.Trace
            Decimated trace
        """
        # Make a copy to avoid modifying the original
        tr_work = tr.copy()
        
        current_freq = float(tr_work.stats.sampling_rate)
        if current_freq <= self.target_freq * (1.0 + 1e-8):
            return tr_work

        ratio = current_freq / float(self.target_freq)
        nearest = int(round(ratio))
        integer_ratio = (
            nearest >= 2
            and abs(current_freq / nearest - self.target_freq) <= 1e-6 * self.target_freq
        )
        if integer_ratio:
            self._decimate_by_integer(tr_work, nearest)
            return tr_work

        # Integer stages must not pass the target. The leftover ratio is then
        # below 2, so the final resample is an interpolation, not a truncation
        # of current/target to an integer.
        max_integer = int(np.floor(ratio))
        if max_integer >= 2:
            self._decimate_by_integer(tr_work, max_integer)
        if tr_work.stats.sampling_rate > self.target_freq * (1.0 + 1e-8):
            tr_work.resample(self.target_freq, no_filter=False)
        return tr_work

    def _decimate_by_integer(self, tr_work: Trace, decim_factor: int) -> None:
        """Cascaded integer decimation with an anti-alias filter at each stage."""
        current_freq = float(tr_work.stats.sampling_rate)
        for factor in self._get_prime_factors(int(decim_factor)):
            nyquist = current_freq / 2.0
            freq = 0.8 * (nyquist / factor)
            tr_work.filter('lowpass', freq=freq, corners=8, zerophase=True)
            tr_work.decimate(factor=factor, no_filter=True)
            current_freq = float(tr_work.stats.sampling_rate)
    
    def decimate_stream(self, st: Stream) -> Stream:
        """
        Decimate all traces in a stream to target frequency.
        
        Parameters
        ----------
        st : obspy.core.stream.Stream
            Input stream to decimate
            
        Returns
        -------
        obspy.core.stream.Stream
            Decimated stream
        """
        st_new = Stream()
        for tr in st:
            st_new += self.decimate_trace(tr)
        return st_new
    
    def apply_decimation_stream(self, st: Stream) -> Stream:
        """
        Prepare data for data processing by applying all processing steps.
        
        Parameters
        ----------
        st : obspy.core.stream.Stream
            Input stream to process
            
        Returns
        -------
        obspy.core.stream.Stream
            Processed stream ready for data processing
            
        Notes
        -----
        This method performs the following steps:
        1. Optional detrending
        2. Optional tapering
        3. Optional pre-decimation filtering
        4. Cascaded decimation with anti-aliasing
        5. Optional post-decimation filtering
        """
        # Make a copy to avoid modifying the original
        st_work = st.copy()
        
        # Detrend if requested
        if self.detrend:
            st_work.detrend('linear')
        
        # Taper if requested
        if self.taper:
            st_work.taper(max_percentage=self.taper_fraction, type='cosine')
        
        # Apply pre-decimation filter if requested
        if self.filter_before_decim:
            st_work.filter('bandpass', 
                         freqmin=self.filter_freq[0],
                         freqmax=self.filter_freq[1],
                         corners=4,
                         zerophase=True)
        
        # Perform cascaded decimation
        st_work = self.decimate_stream(st_work)
        
        # Apply post-decimation filter if requested
        if self.filter_after_decim:
            st_work.filter('bandpass',
                         freqmin=self.filter_freq[0],
                         freqmax=self.filter_freq[1],
                         corners=4,
                         zerophase=True)
        
        return st_work
    
    def apply_decimation_trace(self, tr: Trace) -> Trace:
        """
        Prepare data for data processing by applying all processing steps.
        
        Parameters
        ----------
        tr : obspy.core.trace.Trace
            Input stream to process
            
        Returns
        -------
        obspy.core.trace.Trace
            Processed stream ready for data processing
            
        Notes
        -----
        This method performs the following steps:
        1. Optional detrending
        2. Optional tapering
        3. Optional pre-decimation filtering
        4. Cascaded decimation with anti-aliasing
        5. Optional post-decimation filtering
        """
        # Make a copy to avoid modifying the original
        tr_work = tr.copy()
        
        # Detrend if requested
        if self.detrend:
            tr_work.detrend('linear')
        
        # Taper if requested
        if self.taper:
            tr_work.taper(max_percentage=self.taper_fraction, type='cosine')
        
        # Apply pre-decimation filter if requested
        if self.filter_before_decim:
            tr_work.filter('bandpass', 
                         freqmin=self.filter_freq[0],
                         freqmax=self.filter_freq[1],
                         corners=4,
                         zerophase=True)
        
        # Perform cascaded decimation
        tr_work = self.decimate_trace(tr_work)
        
        # Apply post-decimation filter if requested
        if self.filter_after_decim:
            tr_work.filter('bandpass',
                         freqmin=self.filter_freq[0],
                         freqmax=self.filter_freq[1],
                         corners=4,
                         zerophase=True)
        
        return tr_work