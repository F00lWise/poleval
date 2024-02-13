

# Issues to address
The main issue is that the original poleval keeps using the region class with its full functionality, and all operations need to propagate this functionality.
This becomes clunky in fine data manipulation

# Core Ideas

## Slimmer data format
In a more ideal package, data should be kept closer to the raw data.
One should be able to manipulate the sweeps directly and generate the surrounding info from the config.
* One possibility would be to have a sweep base-class that can be combined in different ways. However, this imposes even more rigid structure on the data.
* On the other end of the spectrum, one could just work with a big np matrix of raw data and keep processing info in a separate datastructure