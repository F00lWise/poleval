diff --git a/haxquantpy b/haxquantpy
index 8719b9e..83599ba 160000
--- a/haxquantpy
+++ b/haxquantpy
@@ -1 +1 @@
-Subproject commit 8719b9eb0f60fff37b524e6b0704f197910dd31b
+Subproject commit 83599baf9be6f3dea1f4fd6fd927c96ed5a002e4
diff --git a/poleval/__init__.py b/poleval/__init__.py
index 94e0614..2666666 100644
--- a/poleval/__init__.py
+++ b/poleval/__init__.py
@@ -2,4 +2,5 @@ from .datahandler import Plotter, ExperimentConfig, Region, Sequence, SequenceGr
 
 from .processing import make_region_modifier, mod_region
 import poleval.utilities
-import poleval.fitter
\ No newline at end of file
+import poleval.fitter
+import poleval.processing as processing
\ No newline at end of file
diff --git a/poleval/__pycache__/__init__.cpython-39.pyc b/poleval/__pycache__/__init__.cpython-39.pyc
index 67090e6..4ce552a 100644
Binary files a/poleval/__pycache__/__init__.cpython-39.pyc and b/poleval/__pycache__/__init__.cpython-39.pyc differ
diff --git a/poleval/__pycache__/datahandler.cpython-39.pyc b/poleval/__pycache__/datahandler.cpython-39.pyc
index 76aadf4..8e178c7 100644
Binary files a/poleval/__pycache__/datahandler.cpython-39.pyc and b/poleval/__pycache__/datahandler.cpython-39.pyc differ
diff --git a/poleval/__pycache__/fitter.cpython-39.pyc b/poleval/__pycache__/fitter.cpython-39.pyc
index f0def11..7e10239 100644
Binary files a/poleval/__pycache__/fitter.cpython-39.pyc and b/poleval/__pycache__/fitter.cpython-39.pyc differ
diff --git a/poleval/__pycache__/processing.cpython-39.pyc b/poleval/__pycache__/processing.cpython-39.pyc
index be519df..65e7857 100644
Binary files a/poleval/__pycache__/processing.cpython-39.pyc and b/poleval/__pycache__/processing.cpython-39.pyc differ
diff --git a/poleval/__pycache__/utilities.cpython-39.pyc b/poleval/__pycache__/utilities.cpython-39.pyc
index 3edfd06..97eede6 100644
Binary files a/poleval/__pycache__/utilities.cpython-39.pyc and b/poleval/__pycache__/utilities.cpython-39.pyc differ
diff --git a/poleval/datahandler.py b/poleval/datahandler.py
index 26375ce..1958f77 100644
--- a/poleval/datahandler.py
+++ b/poleval/datahandler.py
@@ -138,7 +138,7 @@ class ExperimentConfig:
         if plotter is None:
             self.plotter = Plotter(self)
         if 'figure_width' in self.additional_params:
-            self.figure_width = self.additional_params['figure_width']
+            self.figure_width = config_dict['figure_width']
         else:
             self.figure_width = 10
 
@@ -734,7 +734,7 @@ class Region(specqp.Region):
         
         return res
         
-    def plot_fit_result(self, axes=None, data=False, components=True,component_colors = None, colors =None, residuals=False,offset=0, label_components = False, **kwargs):
+    def plot_fit_result(self, axes=None, data=False, components=True,component_colors = None, colors =None, residuals=False,offset=0, label_components = False, show_bg=False, **kwargs):
         """
         Plot the regions fit results
 
@@ -761,7 +761,9 @@ class Region(specqp.Region):
             
         if data:
             self.plot(marker='.', linestyle='', color = p[0].get_color())
-            
+        if show_bg:
+            bg_x, bg_y = self.fitter_object.get_virtual_bg(1, True)
+            plt.plot(bg_x, bg_y+offset, 'k', alpha=0.5)
         if residuals:
             raise NotImplementedError('Do it yourself for now.')
 
@@ -1515,7 +1517,7 @@ class SequenceGroup:
         
     def plot_waterfall(self, core_level, axes=None, offset=None, offset_factor=0.2, show_fit=True,
                        components=True, colormap=None, component_colors=None, textlabel_shift=0.3,
-                       **kwargs):
+                       show_bg=False, **kwargs):
         """
         Plot a waterfall diagram for the given core level.
 
@@ -1530,13 +1532,14 @@ class SequenceGroup:
             component_colors (list of str, optional): The colors to use for the individual fit components. If not provided, the colors from the colormap will be used.
             textlabel_shift (float, optional): The shift value for the text labels. Default is 0.3.
             **kwargs: Additional keyword arguments to pass to the region.plot() function.
+            show_bg (bool, optional: Draw the background of the fit. Default is False.
 
         Returns:
             matplotlib.axes.Axes: The axes object containing the plotted waterfall diagram.
         """
         
         if axes is None:
-            plt.figure(figsize=(5,8))
+            plt.figure(figsize=(10,16))
             axes = plt.gca()
         plt.sca(axes)
 
@@ -1563,7 +1566,8 @@ class SequenceGroup:
             if show_fit:
                 if region.fitter_object is None:
                     raise ValueError(f'No fit result found for region {region._id}.')
-                region.plot_fit_result(data=False, offset=offset*i, components=components, component_colors=component_colors, color=colors[i],label_components=(i==0))
+                region.plot_fit_result(data=False, offset=offset*i, components=components, component_colors=component_colors, color=colors[i],label_components=(i==0), show_bg=show_bg)
+                    
             plt.text(np.max(region.get_data('energy'))+textlabel_shift,offset*i, seq.name, rotation=20, fontsize=10, ha='center', va='bottom', color = colors[i])
             plt.xlim(np.max(region.get_data('energy'))+1, np.min(region.get_data('energy')-0.3))
             
diff --git a/specqp b/specqp
index 3272b7e..8cdf469 160000
--- a/specqp
+++ b/specqp
@@ -1 +1 @@
-Subproject commit 3272b7e3f909a9202be4df0936bee2ca3753c61b
+Subproject commit 8cdf469ea541b3a29a844ff53cf6b9c353469f15
